// Proximity 3D voice chat for LeviLauncher Android (MC 1.26.62.1, FMOD 2.02.x).
//
// Mic (AAudio) -> Opus -> UDP relay -> Opus -> FMOD 3D stream -> game mixer.
//
// Every peer's decoded voice is played through FMOD::System::createStream +
// playSound with FMOD_3D, positioned at the speaker's world position via
// ChannelControl::set3DAttributes. The game's listener (our position) is
// captured from the FMOD::System::set3DListenerAttributes hook. Distance
// falloff (set3DMinMaxDistance) and stereo panning/direction come from FMOD's
// own 3D mixer, so the game's own sound-processing mods (sound physics etc.)
// that hook playSound / set3DAttributes / set3DListenerAttributes process our
// voice automatically, exactly like world sounds.
//
// Position rides the existing voice packets: [1][x f32][y f32][z f32][opus]
// relayed untouched by server.py (it only prepends the sender id).
// Received: [1][id u16][pos 12B][opus].
//
// Game thread driver: ClientInstanceUpdate (signature, 1.26.62.1). Fallback
// driver: the FMOD::System::update hook itself. Mic input (AAudio ->
// VOICE_COMMUNICATION -> Opus) is unchanged; AEC/NS comes from the launcher.

#include <aaudio/AAudio.h>
#include <android/log.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <opus.h>

#include <dlfcn.h>
#include <jni.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <pl/Mod.hpp>
#include <pl/ModMenu.hpp>
#include <pl/memory/Hook.hpp>
#include <pl/memory/Signature.hpp>

#ifndef VC_SERVER_HOST
#define VC_SERVER_HOST "127.0.0.1"
#endif
#ifndef VC_SERVER_PORT
#define VC_SERVER_PORT 24454
#endif

namespace {

constexpr const char *kTag = "VoiceChat";
constexpr const char *kModuleId = "voice_chat.main";
constexpr const char *kMicButtonId = "voice_chat.mic_button";
constexpr const char *kDeafenButtonId = "voice_chat.deafen_button";
constexpr int kMaxTrackedPeers = 6;

// Button icons (SVG). Replace these strings with your own SVG to change the icons.
constexpr const char *kMicSvg =
    R"svg(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect x="24" y="8" width="16" height="30" rx="8" fill="#FFFFFF"/><path d="M16 30a16 16 0 0 0 32 0" fill="none" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/><path d="M32 46v10M24 56h16" stroke="#FFFFFF" stroke-width="4" stroke-linecap="round"/></svg>)svg";
constexpr const char *kHeadphonesSvg =
    R"svg(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><path d="M12 40V32a20 20 0 0 1 40 0v8" fill="none" stroke="#FFFFFF" stroke-width="5" stroke-linecap="round"/><rect x="8" y="36" width="12" height="20" rx="5" fill="#FFFFFF"/><rect x="44" y="36" width="12" height="20" rx="5" fill="#FFFFFF"/></svg>)svg";
constexpr const char *kVolumeKey = "volume";
constexpr const char *kRoomKey = "room";
constexpr const char *kPinKey = "pin";
constexpr const char *kRangeKey = "range";
constexpr const char *kSelfKey = "self_hear";

constexpr int kSampleRate = 48000;
constexpr int kFrame = 960; // 20 ms @ 48 kHz, mono
constexpr int kMaxQueuedFrames = 10;
constexpr int kVoiceGatePeak = 400; // simple noise gate (0..32767)
constexpr int kVoiceHangFrames = 15;

enum : uint8_t { kPktHello = 0, kPktVoice = 1, kPktDiag = 2 };

// 1 (type) + 2 (sender id) + 12 (3 x f32 position) = 15-byte voice header.
constexpr size_t kVoiceHeader = 15;

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, kTag, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, kTag, __VA_ARGS__)

// Keep only letters, digits and "_" (max 16) so the room key is always valid.
std::string sanitizePin(std::string_view value) {
  std::string out;
  for (const char c : value) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') out.push_back(c);
    if (out.size() >= 16) break;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Minimal FMOD 2.02 declarations. Only what we touch; layouts copied verbatim
// from the official fmod_common.h (2.02 line, struct has been append-stable).
// All functions are resolved with dlsym from the game's libfmod.so.
// ---------------------------------------------------------------------------

using FMOD_RESULT = int; // FMOD_OK == 0
using FMOD_TIMEUNIT = unsigned int;

struct FMOD_VECTOR {
  float x, y, z;
};

struct FMOD_SOUND;          // opaque
struct FMOD_CHANNEL;        // opaque
struct FMOD_CHANNELGROUP;   // opaque
struct FMOD_SOUNDGROUP;     // opaque
struct FMOD_ASYNCREADINFO;  // opaque

struct FMOD_GUID {
  unsigned int Data1;
  unsigned short Data2;
  unsigned short Data3;
  unsigned char Data4[8];
};

// Enums are 4 bytes (FORCEINT = 65536) — layout-compatible with FMOD's.
enum FMOD_SOUND_TYPE_E {
  FMOD_SOUND_TYPE_UNKNOWN = 0,
  FMOD_SOUND_TYPE_FORCEINT = 65536
};
enum FMOD_CHANNELORDER_E {
  FMOD_CHANNELORDER_DEFAULT = 0,
  FMOD_CHANNELORDER_FORCEINT = 65536
};
enum FMOD_SOUND_FORMAT_E {
  FMOD_SOUND_FORMAT_NONE = 0,
  FMOD_SOUND_FORMAT_PCM8 = 1,
  FMOD_SOUND_FORMAT_PCM16 = 2,
  FMOD_SOUND_FORMAT_FORCEINT = 65536
};

using FMOD_SOUND_PCMREAD_CALLBACK =
    FMOD_RESULT (*)(FMOD_SOUND *sound, void *data, unsigned int datalen);
using FMOD_SOUND_PCMSETPOS_CALLBACK =
    FMOD_RESULT (*)(FMOD_SOUND *sound, int subsound, unsigned int position,
                    FMOD_TIMEUNIT postype);
using FMOD_SOUND_NONBLOCK_CALLBACK =
    FMOD_RESULT (*)(FMOD_SOUND *sound, FMOD_RESULT result);
using FMOD_FILE_OPEN_CALLBACK = FMOD_RESULT (*)(const char *name,
                                                unsigned int *filesize,
                                                void **handle, void *userdata);
using FMOD_FILE_CLOSE_CALLBACK =
    FMOD_RESULT (*)(void *handle, void *userdata);
using FMOD_FILE_READ_CALLBACK = FMOD_RESULT (*)(void *handle, void *buffer,
                                                unsigned int sizebytes,
                                                unsigned int *bytesread,
                                                void *userdata);
using FMOD_FILE_SEEK_CALLBACK =
    FMOD_RESULT (*)(void *handle, unsigned int pos, void *userdata);
using FMOD_FILE_ASYNCREAD_CALLBACK =
    FMOD_RESULT (*)(FMOD_ASYNCREADINFO *info, void *userdata);
using FMOD_FILE_ASYNCCANCEL_CALLBACK =
    FMOD_RESULT (*)(FMOD_ASYNCREADINFO *info, void *userdata);

// Exact field order of the 2.02 FMOD_CREATESOUNDEXINFO (append-stable ABI).
struct FMOD_CREATESOUNDEXINFO {
  int cbsize;
  unsigned int length;
  unsigned int fileoffset;
  int numchannels;
  int defaultfrequency;
  FMOD_SOUND_FORMAT_E format;
  unsigned int decodebuffersize;
  int initialsubsound;
  int numsubsounds;
  int *inclusionlist;
  int inclusionlistnum;
  FMOD_SOUND_PCMREAD_CALLBACK pcmreadcallback;
  FMOD_SOUND_PCMSETPOS_CALLBACK pcmsetposcallback;
  FMOD_SOUND_NONBLOCK_CALLBACK nonblockcallback;
  const char *dlsname;
  const char *encryptionkey;
  int maxpolyphony;
  void *userdata;
  FMOD_SOUND_TYPE_E suggestedsoundtype;
  FMOD_FILE_OPEN_CALLBACK fileuseropen;
  FMOD_FILE_CLOSE_CALLBACK fileuserclose;
  FMOD_FILE_READ_CALLBACK fileuserread;
  FMOD_FILE_SEEK_CALLBACK fileuserseek;
  FMOD_FILE_ASYNCREAD_CALLBACK fileuserasyncread;
  FMOD_FILE_ASYNCCANCEL_CALLBACK fileuserasynccancel;
  void *fileuserdata;
  int filebuffersize;
  FMOD_CHANNELORDER_E channelorder;
  FMOD_SOUNDGROUP *initialsoundgroup;
  unsigned int initialseekposition;
  FMOD_TIMEUNIT initialseekpostype;
  int ignoresetfilesystem;
  unsigned int audioqueuepolicy;
  unsigned int minmidigranularity;
  int nonblockthreadid;
  FMOD_GUID *fsbguid;
};

enum : unsigned int {
  FMOD_LOOP_NORMAL = 0x00000002,
  FMOD_3D = 0x00000010,
  FMOD_CREATESTREAM = 0x00000080,
  FMOD_OPENUSER = 0x00000400,
};

// C++ member functions: `this` arrives as the first (void*) argument.
using Fn_GetVersion = FMOD_RESULT (*)(void *sys, unsigned int *version);
using Fn_CreateStream = FMOD_RESULT (*)(void *sys, const char *nameOrData,
                                        unsigned int mode,
                                        FMOD_CREATESOUNDEXINFO *exinfo,
                                        FMOD_SOUND **sound);
using Fn_PlaySound = FMOD_RESULT (*)(void *sys, FMOD_SOUND *sound,
                                     FMOD_CHANNELGROUP *channelgroup,
                                     bool paused, FMOD_CHANNEL **channel);
using Fn_Update = FMOD_RESULT (*)(void *sys);
using Fn_SetListener = FMOD_RESULT (*)(void *sys, int listener,
                                       const FMOD_VECTOR *pos,
                                       const FMOD_VECTOR *vel,
                                       const FMOD_VECTOR *forward,
                                       const FMOD_VECTOR *up);
using Fn_Set3DAttrs = FMOD_RESULT (*)(void *channelcontrol,
                                      const FMOD_VECTOR *pos,
                                      const FMOD_VECTOR *vel);
using Fn_Set3DMinMax = FMOD_RESULT (*)(void *channelcontrol, float mindistance,
                                       float maxdistance);
using Fn_SetVolume = FMOD_RESULT (*)(void *channelcontrol, float volume);
using Fn_GetUserData = FMOD_RESULT (*)(FMOD_SOUND *sound, void **userdata);
using Fn_SoundRelease = FMOD_RESULT (*)(FMOD_SOUND *sound);
using Fn_ChannelStop = FMOD_RESULT (*)(void *channelcontrol);

// Verified against libfmod.so (1.26.62.1) with nm -D.
constexpr const char *kSymUpdate = "_ZN4FMOD6System6updateEv";
constexpr const char *kSymListener =
    "_ZN4FMOD6System23set3DListenerAttributesEiPK11FMOD_VECTORS3_S3_S3_";
constexpr const char *kSymGetVersion = "_ZN4FMOD6System10getVersionEPj";
constexpr const char *kSymCreateStream =
    "_ZN4FMOD6System12createStreamEPKcjP22FMOD_CREATESOUNDEXINFOPPNS_5SoundE";
constexpr const char *kSymPlaySound =
    "_ZN4FMOD6System9playSoundEPNS_5SoundEPNS_12ChannelGroupEbPPNS_7ChannelE";
constexpr const char *kSymSet3DAttrs =
    "_ZN4FMOD14ChannelControl15set3DAttributesEPK11FMOD_VECTORS3_";
constexpr const char *kSymSet3DMinMax =
    "_ZN4FMOD14ChannelControl19set3DMinMaxDistanceEff";
constexpr const char *kSymSetVolume = "_ZN4FMOD14ChannelControl9setVolumeEf";
constexpr const char *kSymGetUserData = "_ZN4FMOD5Sound11getUserDataEPPv";
constexpr const char *kSymSoundRelease = "_ZN4FMOD5Sound7releaseEv";
constexpr const char *kSymStop = "_ZN4FMOD14ChannelControl4stopEv";

// ClientInstanceUpdate, 1.26.62.1 (unique scan: exact 0x9b7b338). '?' per hex
// digit; preloader's parser accepts nibble wildcards natively.
constexpr const char *kCiuPattern =
    "E? 0F 1? FC FD 7B 01 A9 ?? ?? ?? A9 ?? ?? ?? A9 ?? ?? ?? A9 ?? ?? ?? A9 "
    "?? ?? ?? A9 FD 43 00 91 FF ?? ?? D1 5? D0 3B D5 ?? 1B 98 52 F? 03 02 2A "
    "?? 1? 40 F9 F? 03 01 2A F? 03 00 AA ?? D5 BB 72";

// Detour originals (filled by pl::memory::hook during install).
void *(*origCiu)(void *, void *, void *, void *) = nullptr;
FMOD_RESULT (*origFmodUpdate)(void *) = nullptr;
FMOD_RESULT (*origListener)(void *, int, const FMOD_VECTOR *, const FMOD_VECTOR *,
                            const FMOD_VECTOR *, const FMOD_VECTOR *) = nullptr;

class VoiceEngine;
VoiceEngine *gEngine = nullptr;

struct Peer {
  OpusDecoder *dec = nullptr;
  std::deque<std::vector<int16_t>> queue; // PCM frames for the FMOD callback
  bool primed = false;                    // jitter buffer primed (>= 2 frames)
  size_t byteOff = 0;                     // partial-frame read offset
  std::mutex qMtx;                        // guards queue/primed/byteOff

  // World position from the peer's voice packets (MC coords). Written by the
  // net thread under mPeersMutex, consumed by the game thread (maintenance).
  float px = 0, py = 0, pz = 0;
  bool posDirty = false;

  // FMOD objects, owned by the game thread after creation.
  FMOD_SOUND *sound = nullptr;
  FMOD_CHANNEL *chan = nullptr;
  float appliedVol = -1.0f;
  float appliedRange = -1.0f;
};

// Bridges libfmod.so: symbol resolution, System*/listener capture, hooks.
class FmodBridge {
public:
  // Called directly from the game thread.
  Fn_CreateStream pCreateStream = nullptr;
  Fn_PlaySound pPlaySound = nullptr;
  Fn_Set3DAttrs pSet3DAttrs = nullptr;
  Fn_Set3DMinMax pSet3DMinMax = nullptr;
  Fn_SetVolume pSetVolume = nullptr;
  Fn_GetUserData pGetUserData = nullptr;
  Fn_SoundRelease pSoundRelease = nullptr;
  Fn_ChannelStop pStop = nullptr;
  Fn_GetVersion pGetVersion = nullptr;

  bool resolveApi() {
    if (!mFmodLib) return false;
    auto S = [this](const char *n) -> void * { return dlsym(mFmodLib, n); };
    pGetVersion = reinterpret_cast<Fn_GetVersion>(S(kSymGetVersion));
    pCreateStream = reinterpret_cast<Fn_CreateStream>(S(kSymCreateStream));
    pPlaySound = reinterpret_cast<Fn_PlaySound>(S(kSymPlaySound));
    pSet3DAttrs = reinterpret_cast<Fn_Set3DAttrs>(S(kSymSet3DAttrs));
    pSet3DMinMax = reinterpret_cast<Fn_Set3DMinMax>(S(kSymSet3DMinMax));
    pSetVolume = reinterpret_cast<Fn_SetVolume>(S(kSymSetVolume));
    pGetUserData = reinterpret_cast<Fn_GetUserData>(S(kSymGetUserData));
    pSoundRelease = reinterpret_cast<Fn_SoundRelease>(S(kSymSoundRelease));
    pStop = reinterpret_cast<Fn_ChannelStop>(S(kSymStop));
    return pGetVersion && pCreateStream && pPlaySound && pSet3DAttrs &&
           pSet3DMinMax && pSetVolume && pGetUserData && pSoundRelease && pStop;
  }

  bool systemReady() const {
    return mSystem.load(std::memory_order_acquire) != nullptr;
  }

  // FMOD::System* captured from the update detour (member functions need it
  // as their implicit `this` argument).
  void *system() const { return mSystem.load(std::memory_order_acquire); }

  bool ciuHooked() const { return mCiuHooked.load(); }

  // Listener state in Minecraft coordinates (captured on the FMOD hook).
  std::atomic<bool> mHasListener{false};
  std::atomic<float> mLisX{0}, mLisY{0}, mLisZ{0};
  std::atomic<float> mFwdX{0}, mFwdY{0}, mFwdZ{0};

  void onSystem(void *sys);          // defined below (needs gEngine)
  void captureListener(const FMOD_VECTOR *pos, const FMOD_VECTOR *fwd);

  void startWatcher();
  void stopWatcher();
  void watchLoop();

private:
  std::atomic<void *> mSystem{nullptr};
  void *mGameLib = nullptr;
  void *mFmodLib = nullptr;
  std::atomic<bool> mStopWatch{false};
  std::atomic<bool> mCiuHooked{false};
  std::atomic<bool> mListenerNoted{false};
  std::thread mWatch;
  pl::memory::HookHandle mCiuHandle;
  pl::memory::HookHandle mUpdateHandle;
  pl::memory::HookHandle mListenerHandle;
};

FmodBridge gBridge;

class VoiceEngine {
public:
  void start() {
    if (mRunning.exchange(true)) {
      return;
    }
    int err = 0;
    mEncoder = opus_encoder_create(kSampleRate, 1, OPUS_APPLICATION_VOIP, &err);
    if (!mEncoder || err != OPUS_OK) {
      LOGE("opus_encoder_create failed: %d", err);
      mRunning = false;
      return;
    }
    opus_encoder_ctl(mEncoder, OPUS_SET_BITRATE(24000));
    opus_encoder_ctl(mEncoder, OPUS_SET_COMPLEXITY(5));
    opus_encoder_ctl(mEncoder, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE));

    mIn = openStream(AAUDIO_DIRECTION_INPUT);
    if (!mIn) {
      LOGE("Mic stream failed. Is the microphone permission granted to the launcher?");
    } else {
      // Auto-enable the launcher's built-in voice processing (VoiceHook —
      // AEC3 + RNNoise + WebRTC NS). Strictly best-effort and off-thread:
      // it must never block or crash startup.
      std::thread([this] { enableLauncherVoiceFx(); }).detach();
    }

    mNetThread = std::thread([this] { netLoop(); });
    if (mIn) {
      mCaptureThread = std::thread([this] { captureLoop(); });
    }
    LOGI("3D voice started, server %s:%d", VC_SERVER_HOST, VC_SERVER_PORT);
  }

  void stop() {
    if (!mRunning.exchange(false)) {
      return;
    }
    if (mCaptureThread.joinable()) mCaptureThread.join();
    if (mNetThread.joinable()) mNetThread.join();

    closeStream(mIn);
    if (mSock >= 0) {
      close(mSock);
      mSock = -1;
    }
    if (mEncoder) {
      opus_encoder_destroy(mEncoder);
      mEncoder = nullptr;
    }
    {
      std::lock_guard lock(mPeersMutex);
      for (auto &[id, peer] : mPeers) {
        releaseVoice(peer);
        if (peer.dec) opus_decoder_destroy(peer.dec);
      }
      mPeers.clear();
      releaseVoice(mSelfPeer);
      std::lock_guard q(mSelfPeer.qMtx);
      mSelfPeer.queue.clear();
      mSelfPeer.primed = false;
      mSelfPeer.byteOff = 0;
    }
    LOGI("Stopped");
  }

  VoiceEngine() {
    for (auto &v : mPeerVol) v = 1.0f;
  }

  // Room 0 = not in any room (silent). Room 1..99 + PIN 0..9999 = private group.
  void setRoom(int room) {
    mRoomNumber = room;
    applyRoom();
  }
  void setPin(const std::string &pin) {
    {
      std::lock_guard lock(mRoomMutex);
      mRoomPin = pin;
    }
    applyRoom();
  }

  // Short status text; the net thread sends it to the server, which prints it in Termux.
  void note(const std::string &text) {
    LOGI("%s", text.c_str());
    std::lock_guard lock(mDiagMutex);
    if (mDiag.size() < 30) mDiag.push_back(text);
  }

  void setMuted(bool muted) { mMuted = muted; }
  void setDeafened(bool deafened) { mDeafened = deafened; }
  // Player ids are assigned by the server in join order (1, 2, 3...). 0.0 = muted.
  void setPeerVolume(int id, float volume) {
    if (id >= 1 && id <= kMaxTrackedPeers) mPeerVol[id - 1] = volume;
  }
  void setVolume(float volume) { mVolume = volume; }
  void setRange(float blocks) { mRange.store(std::clamp(blocks, 4.0f, 128.0f)); }
  void setSelfHear(bool on) { mSelfHear.store(on); }

  // Per-frame FMOD maintenance. Runs on the game thread from the
  // ClientInstanceUpdate detour (fallback: the FMOD::System::update detour).
  // Creates voice streams for new peers, applies queued positions, volumes,
  // range and the optional self-monitor channel. Everything under mPeersMutex.
  void maintenance() {
    if (!mRunning.load()) return;
    FmodBridge &b = gBridge;
    if (!b.systemReady()) return;

    const float range = std::clamp(mRange.load(), 4.0f, 128.0f);
    std::lock_guard lock(mPeersMutex);

    for (auto &[id, peer] : mPeers) {
      if (!peer.sound && !createVoice(b, peer, range)) continue;
      if (peer.posDirty) {
        // Minecraft (+X east, +Y up, +Z south) -> FMOD (+X right, +Y up,
        // +Z forward, left-handed): negate X. Velocity omitted (no doppler).
        const FMOD_VECTOR p{-peer.px, peer.py, peer.pz};
        b.pSet3DAttrs(peer.chan, &p, nullptr);
        peer.posDirty = false;
      }
      if (peer.appliedRange != range) {
        b.pSet3DMinMax(peer.chan, 1.0f, range);
        peer.appliedRange = range;
      }
      float vol = mVolume.load() *
                  ((id >= 1 && id <= kMaxTrackedPeers)
                       ? mPeerVol[id - 1].load()
                       : 1.0f);
      if (mDeafened.load()) vol = 0.0f;
      if (vol != peer.appliedVol) {
        b.pSetVolume(peer.chan, vol);
        peer.appliedVol = vol;
      }
    }

    maintainSelf(b, range);
  }

private:
  std::atomic_bool mRunning{false};
  std::atomic_bool mMuted{false};
  std::atomic_int mRoomNumber{0};
  std::atomic<int64_t> mRoomChangedMs{0};
  std::atomic_bool mInRoom{false};
  std::atomic_bool mRoomDirty{true};
  std::mutex mRoomMutex;
  std::string mRoomPin;
  std::mutex mDiagMutex;
  std::vector<std::string> mDiag;
  std::atomic_bool mDeafened{false};
  std::atomic<float> mPeerVol[kMaxTrackedPeers];
  std::atomic<float> mVolume{1.0f};
  std::atomic<float> mRange{32.0f};
  std::atomic_bool mSelfHear{false};
  std::atomic_int mSock{-1};

  OpusEncoder *mEncoder = nullptr;
  AAudioStream *mIn = nullptr;
  std::thread mCaptureThread, mNetThread;

  std::mutex mPeersMutex;
  std::unordered_map<uint16_t, Peer> mPeers;
  Peer mSelfPeer; // local "hear yourself" channel (no decoder, PCM fed directly)

  static int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  std::string roomKey() {
    std::lock_guard lock(mRoomMutex);
    return "r" + std::to_string(mRoomNumber.load()) + "-" + mRoomPin;
  }

  void applyRoom() {
    mInRoom = mRoomNumber > 0;
    mRoomChangedMs = nowMs();
    mRoomDirty = true;
    // Forget everyone from the old room (stop their FMOD voices first).
    std::lock_guard lock(mPeersMutex);
    for (auto &[id, peer] : mPeers) {
      releaseVoice(peer);
      if (peer.dec) opus_decoder_destroy(peer.dec);
    }
    mPeers.clear();
  }

  // Auto-enable the launcher's built-in voice processing — VoiceHook
  // (org.levimc.launcher.audio): in-process capture hooks running WebRTC AEC3
  // + RNNoise + WebRTC NS over our mic stream ("the game AEC/NS"). Writes the
  // lab prefs (voice_dsp: hook_enabled / ns_mode=Highest / max_quality), then
  // re-runs installFromPrefs so they take effect, then refresh() so our .so's
  // GOT entries get patched too. Strictly best-effort: runs off-thread, every
  // failure is only noted — it can never block or crash game startup.
  void enableLauncherVoiceFx() {
    auto *self = ll::mod::NativeMod::current();
    JavaVM *vm = self ? self->getJavaVM() : nullptr;
    if (!vm) {
      note("voicefx: no JavaVM");
      return;
    }
    JNIEnv *env = nullptr;
    bool attached = false;
    if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) {
      if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK || !env) {
        note("voicefx: JNI attach failed");
        return;
      }
      attached = true;
    }
    if (env->PushLocalFrame(32) != 0) {
      note("voicefx: local frame failed");
      if (attached) vm->DetachCurrentThread();
      return;
    }

    jclass vh = env->FindClass("org/levimc/launcher/audio/VoiceHook");
    if (!vh) {
      env->ExceptionClear();
      note("voicefx: launcher VoiceHook not present (stock launcher?)");
      env->PopLocalFrame(nullptr);
      if (attached) vm->DetachCurrentThread();
      return;
    }

    // Application context (needed for SharedPreferences).
    jobject app = nullptr;
    jclass at = env->FindClass("android/app/ActivityThread");
    if (at) {
      jmethodID curApp =
          env->GetStaticMethodID(at, "currentApplication", "()Landroid/app/Application;");
      if (curApp) {
        app = env->CallStaticObjectMethod(at, curApp);
        if (env->ExceptionCheck()) {
          env->ExceptionClear();
          app = nullptr;
        }
      } else {
        env->ExceptionClear();
      }
    } else {
      env->ExceptionClear();
    }
    if (!app) {
      note("voicefx: no Application context");
      env->PopLocalFrame(nullptr);
      if (attached) vm->DetachCurrentThread();
      return;
    }

    // Persist: hook_enabled=true, ns_mode=5 (RNNoise + WebRTC NS = "Highest"),
    // max_quality=true — the lab screen then shows exactly what we set.
    jclass ctxCls = env->GetObjectClass(app);
    jmethodID getPrefs = env->GetMethodID(
        ctxCls, "getSharedPreferences",
        "(Ljava/lang/String;I)Landroid/content/SharedPreferences;");
    if (!getPrefs) {
      env->ExceptionClear();
      env->PopLocalFrame(nullptr);
      if (attached) vm->DetachCurrentThread();
      return;
    }
    jstring name = env->NewStringUTF("voice_dsp");
    jobject prefs = env->CallObjectMethod(app, getPrefs, name, 0 /* MODE_PRIVATE */);
    if (env->ExceptionCheck() || !prefs) {
      env->ExceptionClear();
      note("voicefx: prefs unavailable");
      env->PopLocalFrame(nullptr);
      if (attached) vm->DetachCurrentThread();
      return;
    }
    jclass spCls = env->GetObjectClass(prefs);
    jmethodID edit = env->GetMethodID(
        spCls, "edit", "()Landroid/content/SharedPreferences$Editor;");
    jobject ed = nullptr;
    if (edit) {
      ed = env->CallObjectMethod(prefs, edit);
      if (env->ExceptionCheck()) {
        env->ExceptionClear();
        ed = nullptr;
      }
    } else {
      env->ExceptionClear();
    }
    if (ed) {
      jclass edCls = env->GetObjectClass(ed);
      jmethodID putBool = env->GetMethodID(
          edCls, "putBoolean",
          "(Ljava/lang/String;Z)Landroid/content/SharedPreferences$Editor;");
      jmethodID putInt = env->GetMethodID(
          edCls, "putInt",
          "(Ljava/lang/String;I)Landroid/content/SharedPreferences$Editor;");
      jmethodID apply = env->GetMethodID(edCls, "apply", "()V");
      jobject cur = ed;
      if (putBool) {
        jstring k1 = env->NewStringUTF("hook_enabled");
        cur = env->CallObjectMethod(cur, putBool, k1, static_cast<jboolean>(1));
        if (env->ExceptionCheck()) {
          env->ExceptionClear();
          cur = ed;
        }
        jstring k2 = env->NewStringUTF("max_quality");
        cur = env->CallObjectMethod(cur, putBool, k2, static_cast<jboolean>(1));
        if (env->ExceptionCheck()) {
          env->ExceptionClear();
          cur = ed;
        }
      } else {
        env->ExceptionClear();
      }
      if (putInt) {
        jstring k3 = env->NewStringUTF("ns_mode");
        cur = env->CallObjectMethod(cur, putInt, k3, static_cast<jint>(5));
        if (env->ExceptionCheck()) {
          env->ExceptionClear();
          cur = ed;
        }
      } else {
        env->ExceptionClear();
      }
      if (apply) {
        env->CallVoidMethod(cur, apply);
        if (env->ExceptionCheck()) env->ExceptionClear();
      } else {
        env->ExceptionClear();
      }
    }

    // (Re)install with those prefs — installFromPrefs is documented safe to
    // call repeatedly; it applies the settings + setEnabled(hook_enabled).
    bool installed = false;
    jmethodID install = env->GetStaticMethodID(
        vh, "installFromPrefs", "(Landroid/content/Context;)Z");
    if (install) {
      installed = env->CallStaticBooleanMethod(vh, install, app) == JNI_TRUE;
      if (env->ExceptionCheck()) {
        env->ExceptionClear();
        installed = false;
      }
    } else {
      env->ExceptionClear();
    }

    // Patch our freshly-loaded .so's GOT entries for the hooked symbols.
    jmethodID refresh = env->GetStaticMethodID(vh, "refresh", "()Z");
    if (refresh && installed) {
      env->CallStaticBooleanMethod(vh, refresh);
      if (env->ExceptionCheck()) env->ExceptionClear();
    } else {
      env->ExceptionClear();
    }

    // Surface the hook's own status in our diag channel (logcat VoiceChat).
    jmethodID status =
        env->GetStaticMethodID(vh, "status", "()Ljava/lang/String;");
    if (status) {
      jobject js = env->CallStaticObjectMethod(vh, status);
      if (env->ExceptionCheck()) {
        env->ExceptionClear();
        js = nullptr;
      }
      if (js) {
        const char *utf = env->GetStringUTFChars(static_cast<jstring>(js), nullptr);
        if (utf) {
          note(std::string("voicefx: ") + utf + (installed ? " [auto-on]" : ""));
          env->ReleaseStringUTFChars(static_cast<jstring>(js), utf);
        }
      }
    } else {
      env->ExceptionClear();
    }

    env->PopLocalFrame(nullptr);
    if (attached) vm->DetachCurrentThread();
  }

  static void releaseVoice(Peer &p) {
    if (p.chan && gBridge.pStop) gBridge.pStop(p.chan);
    if (p.sound && gBridge.pSoundRelease) gBridge.pSoundRelease(p.sound);
    p.chan = nullptr;
    p.sound = nullptr;
    p.appliedVol = -1.0f;
    p.appliedRange = -1.0f;
  }

  // FMOD callback: pulls PCM out of the peer's jitter queue. Runs on FMOD's
  // mixer thread. Silence when under-primed or underrunning.
  static FMOD_RESULT pcmRead(FMOD_SOUND *sound, void *data,
                             unsigned int datalen) {
    auto *out = static_cast<int16_t *>(data);
    const size_t samples = datalen / sizeof(int16_t);

    Peer *peer = nullptr;
    if (gBridge.pGetUserData) {
      void *ud = nullptr;
      if (gBridge.pGetUserData(sound, &ud) == 0 && ud) {
        peer = static_cast<Peer *>(ud);
      }
    }
    if (!peer) {
      std::memset(data, 0, datalen);
      return 0;
    }

    std::lock_guard lock(peer->qMtx);
    if (!peer->primed) {
      if (peer->queue.size() < 2) {  // small jitter buffer before first audio
        std::memset(data, 0, datalen);
        return 0;
      }
      peer->primed = true;
    }

    size_t written = 0;
    while (written < samples) {
      if (peer->queue.empty()) {
        peer->primed = false; // underrun: re-prime on the next gap
        break;
      }
      auto &frame = peer->queue.front();
      const size_t fsz = frame.size();
      if (peer->byteOff >= fsz) {
        peer->queue.pop_front();
        peer->byteOff = 0;
        continue;
      }
      const size_t take = std::min(fsz - peer->byteOff, samples - written);
      std::memcpy(out + written, frame.data() + peer->byteOff,
                  take * sizeof(int16_t));
      written += take;
      peer->byteOff += take;
      if (peer->byteOff >= fsz) {
        peer->queue.pop_front();
        peer->byteOff = 0;
      }
    }
    if (written < samples) {
      std::memset(out + written, 0, (samples - written) * sizeof(int16_t));
    }
    return 0;
  }

  // Creates the FMOD_3D OPENUSER stream + channel for a peer (game thread).
  bool createVoice(FmodBridge &b, Peer &peer, float range) {
    FMOD_CREATESOUNDEXINFO ex{};
    ex.cbsize = static_cast<int>(sizeof(FMOD_CREATESOUNDEXINFO));
    ex.length = static_cast<unsigned int>(kSampleRate) * sizeof(int16_t);
    ex.numchannels = 1;
    ex.defaultfrequency = kSampleRate;
    ex.format = FMOD_SOUND_FORMAT_PCM16;
    ex.decodebuffersize = kFrame; // 960 samples ~= one Opus frame per pull
    ex.pcmreadcallback = &VoiceEngine::pcmRead;
    ex.userdata = &peer; // recovered in pcmRead via Sound::getUserData

    const unsigned int mode =
        FMOD_3D | FMOD_LOOP_NORMAL | FMOD_OPENUSER | FMOD_CREATESTREAM;

    FMOD_SOUND *snd = nullptr;
    const int r1 = b.pCreateStream(b.system(), nullptr, mode, &ex, &snd);
    if (r1 != 0 || !snd) {
      note("createStream failed (" + std::to_string(r1) + ")");
      return false;
    }
    FMOD_CHANNEL *ch = nullptr;
    const int r2 = b.pPlaySound(b.system(), snd, nullptr, false, &ch);
    if (r2 != 0 || !ch) {
      b.pSoundRelease(snd);
      note("playSound failed (" + std::to_string(r2) + ")");
      return false;
    }
    peer.sound = snd;
    peer.chan = ch;
    b.pSet3DMinMax(ch, 1.0f, range);
    peer.appliedRange = range;
    const FMOD_VECTOR p{-peer.px, peer.py, peer.pz};
    b.pSet3DAttrs(ch, &p, nullptr);
    peer.posDirty = false;
    peer.appliedVol = -1.0f;
    return true;
  }

  // "Hear your own voice" channel, played at the listener's own position.
  void maintainSelf(FmodBridge &b, float range) {
    const bool want = mSelfHear.load() && mInRoom.load();
    if (want && !mSelfPeer.sound) {
      mSelfPeer.px = b.mLisX.load();
      mSelfPeer.py = b.mLisY.load();
      mSelfPeer.pz = b.mLisZ.load();
      if (createVoice(b, mSelfPeer, range)) note("self voice ON");
    } else if (!want && mSelfPeer.sound) {
      releaseVoice(mSelfPeer);
      std::lock_guard q(mSelfPeer.qMtx);
      mSelfPeer.queue.clear();
      mSelfPeer.primed = false;
      mSelfPeer.byteOff = 0;
      note("self voice OFF");
    }
    if (!mSelfPeer.sound) return;

    // Track the listener every frame (same MC -> FMOD X flip).
    const FMOD_VECTOR p{-b.mLisX.load(), b.mLisY.load(), b.mLisZ.load()};
    b.pSet3DAttrs(mSelfPeer.chan, &p, nullptr);
    if (mSelfPeer.appliedRange != range) {
      b.pSet3DMinMax(mSelfPeer.chan, 1.0f, range);
      mSelfPeer.appliedRange = range;
    }
    float vol = mDeafened.load() ? 0.0f : mVolume.load();
    if (vol != mSelfPeer.appliedVol) {
      b.pSetVolume(mSelfPeer.chan, vol);
      mSelfPeer.appliedVol = vol;
    }
  }

  static AAudioStream *openStream(aaudio_direction_t dir) {
    AAudioStreamBuilder *b = nullptr;
    if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return nullptr;
    AAudioStreamBuilder_setDirection(b, dir);
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
    AAudioStreamBuilder_setChannelCount(b, 1);
    AAudioStreamBuilder_setSampleRate(b, kSampleRate);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    if (dir == AAUDIO_DIRECTION_INPUT) {
      AAudioStreamBuilder_setInputPreset(b, AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION);
    } else {
      AAudioStreamBuilder_setUsage(b, AAUDIO_USAGE_GAME);
    }
    AAudioStream *s = nullptr;
    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &s);
    AAudioStreamBuilder_delete(b);
    if (r != AAUDIO_OK) {
      LOGE("openStream(%d) failed: %s", dir, AAudio_convertResultToText(r));
      return nullptr;
    }
    if (AAudioStream_requestStart(s) != AAUDIO_OK) {
      AAudioStream_close(s);
      return nullptr;
    }
    return s;
  }

  static void closeStream(AAudioStream *&s) {
    if (s) {
      AAudioStream_requestStop(s);
      AAudioStream_close(s);
      s = nullptr;
    }
  }

  bool openSocket() {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    addrinfo *res = nullptr;
    const std::string port = std::to_string(VC_SERVER_PORT);
    if (getaddrinfo(VC_SERVER_HOST, port.c_str(), &hints, &res) != 0 || !res) {
      LOGE("Cannot resolve %s", VC_SERVER_HOST);
      return false;
    }
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0 || connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
      LOGE("Socket connect failed");
      if (fd >= 0) close(fd);
      freeaddrinfo(res);
      return false;
    }
    freeaddrinfo(res);
    timeval tv{0, 200 * 1000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    mSock = fd;
    return true;
  }

  // Receives voice from the server, decodes it and queues it per speaker.
  // Packet: [1][sender id u16][pos 3 x f32, MC coords][opus payload].
  void netLoop() {
    while (mRunning && !openSocket()) {
      std::this_thread::sleep_for(std::chrono::seconds(3));
    }
    note(std::string("3D voice up: mic=") + (mIn ? "ok" : "FAILED") +
         " output=fmod3d");
    auto lastHello = std::chrono::steady_clock::time_point{};
    unsigned char buf[1500];

    while (mRunning) {
      const auto now = std::chrono::steady_clock::now();
      const bool settled = nowMs() - mRoomChangedMs >= 600; // wait while the PIN is being typed
      if (settled && (mRoomDirty.exchange(false) || now - lastHello >= std::chrono::seconds(2))) {
        // hello = [0][room key]. Room 0 says hello from "lobby" (no voice there).
        const std::string key = mInRoom ? roomKey() : std::string("lobby");
        unsigned char hello[1 + 32];
        hello[0] = kPktHello;
        const size_t roomLen = std::min<size_t>(key.size(), 32);
        std::memcpy(hello + 1, key.data(), roomLen);
        send(mSock, hello, 1 + roomLen, 0);
        lastHello = now;
      }
      std::vector<std::string> pending;
      {
        std::lock_guard lock(mDiagMutex);
        pending.swap(mDiag);
      }
      for (const auto &text : pending) {
        unsigned char msg[1 + 120];
        msg[0] = kPktDiag;
        const size_t len = std::min<size_t>(text.size(), 120);
        std::memcpy(msg + 1, text.data(), len);
        send(mSock, msg, 1 + len, 0);
      }
      const ssize_t n = recv(mSock, buf, sizeof(buf), 0);
      if (n < static_cast<ssize_t>(kVoiceHeader + 1) || buf[0] != kPktVoice ||
          !mInRoom) {
        continue;
      }

      const uint16_t id = static_cast<uint16_t>((buf[1] << 8) | buf[2]);
      float rpos[3];
      std::memcpy(rpos, buf + 3, 12);
      if (!std::isfinite(rpos[0]) || !std::isfinite(rpos[1]) ||
          !std::isfinite(rpos[2])) {
        continue;
      }

      std::lock_guard lock(mPeersMutex);
      Peer &peer = mPeers[id];
      if (!peer.dec) {
        int err = 0;
        peer.dec = opus_decoder_create(kSampleRate, 1, &err);
        if (!peer.dec || err != OPUS_OK) {
          peer.dec = nullptr;
          mPeers.erase(id);
          continue;
        }
      }
      peer.px = rpos[0];
      peer.py = rpos[1];
      peer.pz = rpos[2];
      peer.posDirty = true;

      int16_t pcm[kFrame];
      const int got = opus_decode(peer.dec, buf + kVoiceHeader,
                                  static_cast<opus_int32>(n - kVoiceHeader),
                                  pcm, kFrame, 0);
      if (got <= 0) continue;
      std::lock_guard q(peer.qMtx);
      std::vector<int16_t> frame(kFrame, 0);
      std::copy(pcm, pcm + std::min(got, kFrame), frame.begin());
      peer.queue.push_back(std::move(frame));
      while (peer.queue.size() > kMaxQueuedFrames) peer.queue.pop_front();
    }
  }

  // Reads the mic, encodes 20 ms frames and sends them with our position.
  // Packet: [1][pos 3 x f32][opus].
  void captureLoop() {
    int16_t pcm[kFrame];
    unsigned char out[1 + 12 + 400];
    int hang = 0;

    while (mRunning) {
      int got = 0;
      while (got < kFrame && mRunning) {
        const int32_t r = AAudioStream_read(mIn, pcm + got, kFrame - got, 100 * 1000000LL);
        if (r < 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          break;
        }
        got += r;
      }
      if (got < kFrame) continue;

      // Self-monitor feeds even below the gate (acts as a mic check), but
      // only while actually allowed to transmit.
      if (mSelfHear.load() && !mMuted.load() && !mDeafened.load() &&
          mInRoom.load() && !mRoomDirty.load()) {
        std::lock_guard q(mSelfPeer.qMtx);
        mSelfPeer.queue.emplace_back(pcm, pcm + kFrame);
        while (mSelfPeer.queue.size() > kMaxQueuedFrames) {
          mSelfPeer.queue.pop_front();
        }
      }

      if (mMuted || mDeafened || !mInRoom || mRoomDirty || mSock < 0) continue;

      int peak = 0;
      for (int i = 0; i < kFrame; ++i) peak = std::max(peak, std::abs(static_cast<int>(pcm[i])));
      if (peak > kVoiceGatePeak) {
        hang = kVoiceHangFrames;
      } else if (hang > 0) {
        --hang;
      }
      if (hang == 0) continue; // silence: don't waste bandwidth

      const opus_int32 bytes =
          opus_encode(mEncoder, pcm, kFrame, out + 13, sizeof(out) - 13);
      if (bytes > 0) {
        out[0] = kPktVoice;
        const float lp[3] = {gBridge.mLisX.load(), gBridge.mLisY.load(),
                             gBridge.mLisZ.load()};
        std::memcpy(out + 1, lp, 12);
        send(mSock, out, static_cast<size_t>(bytes) + 13, 0);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Detours (file scope so the preloader hook API can take their addresses).
// ---------------------------------------------------------------------------

// Universal register passthrough: preserves whatever the real signature is
// (1.26.62.1 CIU is (this, bool) in Resound's 1.26.52 notes; passing every
// arg through untouched is safe either way).
void *ciuDetour(void *a, void *b, void *c, void *d) {
  if (gEngine) gEngine->maintenance();
  return origCiu ? origCiu(a, b, c, d) : nullptr;
}

FMOD_RESULT fmodUpdateDetour(void *sys) {
  gBridge.onSystem(sys);
  // If the CIU signature/hook failed, FMOD's own update becomes the driver.
  if (!gBridge.ciuHooked() && gEngine) gEngine->maintenance();
  return origFmodUpdate ? origFmodUpdate(sys) : 0;
}

FMOD_RESULT listenerDetour(void *sys, int idx, const FMOD_VECTOR *pos,
                           const FMOD_VECTOR *vel, const FMOD_VECTOR *fwd,
                           const FMOD_VECTOR *up) {
  if (idx == 0) gBridge.captureListener(pos, fwd);
  return origListener ? origListener(sys, idx, pos, vel, fwd, up) : 0;
}

// ---------------------------------------------------------------------------
// FmodBridge out-of-class bits (need VoiceEngine + detours in scope).
// ---------------------------------------------------------------------------

void FmodBridge::onSystem(void *sys) {
  void *expected = nullptr;
  if (!mSystem.compare_exchange_strong(expected, sys)) return;
  if (pGetVersion && gEngine) {
    unsigned int ver = 0;
    if (pGetVersion(sys, &ver) == 0) {
      const int major = ((ver >> 12) & 0xF) * 10 + ((ver >> 8) & 0xF);
      const int minor = ((ver >> 4) & 0xF) * 10 + (ver & 0xF);
      const int prod = (ver >> 16) & 0xFFFF;
      char text[48];
      std::snprintf(text, sizeof(text), "fmod system up: version %d.%02d.%d",
                    prod, major, minor);
      gEngine->note(text);
    }
  }
}

void FmodBridge::captureListener(const FMOD_VECTOR *pos,
                                 const FMOD_VECTOR *fwd) {
  if (!pos || !fwd) return;
  if (!std::isfinite(pos->x) || !std::isfinite(pos->y) ||
      !std::isfinite(pos->z)) {
    return;
  }
  if (!std::isfinite(fwd->x) || !std::isfinite(fwd->y) ||
      !std::isfinite(fwd->z)) {
    return;
  }
  if (fwd->x == 0.0f && fwd->y == 0.0f && fwd->z == 0.0f) {
    return; // degenerate orientation the game emits during startup
  }
  mLisX.store(pos->x);
  mLisY.store(pos->y);
  mLisZ.store(pos->z);
  mFwdX.store(fwd->x);
  mFwdY.store(fwd->y);
  mFwdZ.store(fwd->z);
  mHasListener.store(true, std::memory_order_release);
  if (!mListenerNoted.exchange(true) && gEngine) {
    gEngine->note("listener capture active");
  }
}

void FmodBridge::watchLoop() {
  // Wait until both game and FMOD libraries are mapped (preloader loads
  // before the game; Resound's timing: 150 ms poll + 400 ms settle).
  for (;;) {
    if (mStopWatch.load()) return;
    void *g = dlopen("libminecraftpe.so", RTLD_NOW | RTLD_NOLOAD);
    void *f = dlopen("libfmod.so", RTLD_NOW | RTLD_NOLOAD);
    const bool both = g && f;
    if (g) dlclose(g);
    if (f) dlclose(f);
    if (both) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
  }
  if (mStopWatch.load()) return;
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  if (mStopWatch.load()) return;

  mGameLib = dlopen("libminecraftpe.so", RTLD_NOW | RTLD_NOLOAD);
  mFmodLib = dlopen("libfmod.so", RTLD_NOW | RTLD_NOLOAD);
  if (!mGameLib || !mFmodLib) {
    if (gEngine) gEngine->note("lib open failed (game/fmod)");
    return;
  }

  if (!resolveApi()) {
    if (gEngine) gEngine->note("fmod symbol resolve FAILED");
    return;
  }
  if (gEngine) gEngine->note("fmod api resolved");

  // Hook FMOD::System::update (system capture + fallback driver) and
  // FMOD::System::set3DListenerAttributes (our position). Both chain with
  // any other mod hooking the same symbols (preloader hook priorities).
  void *uAddr = dlsym(mFmodLib, kSymUpdate);
  void *lAddr = dlsym(mFmodLib, kSymListener);
  if (uAddr) {
    mUpdateHandle = pl::memory::HookHandle(
        uAddr, reinterpret_cast<void *>(fmodUpdateDetour),
        reinterpret_cast<void **>(&origFmodUpdate));
    if (gEngine) {
      gEngine->note(mUpdateHandle.installed() ? "fmod update hook ok"
                                              : "fmod update hook FAILED");
    }
  }
  if (lAddr) {
    mListenerHandle = pl::memory::HookHandle(
        lAddr, reinterpret_cast<void *>(listenerDetour),
        reinterpret_cast<void **>(&origListener));
    if (gEngine) {
      gEngine->note(mListenerHandle.installed() ? "fmod listener hook ok"
                                                : "fmod listener hook FAILED");
    }
  }

  // ClientInstanceUpdate: main game-thread driver.
  const std::string pattern(kCiuPattern);
  std::vector<std::string> patterns{pattern};
  const auto found = pl::memory::resolveSignatures(patterns, "libminecraftpe.so");
  uintptr_t ciu = 0;
  const auto it = found.find(pattern);
  if (it != found.end()) ciu = it->second;
  if (ciu) {
    mCiuHandle = pl::memory::HookHandle(
        reinterpret_cast<void *>(ciu), reinterpret_cast<void *>(ciuDetour),
        reinterpret_cast<void **>(&origCiu));
    if (mCiuHandle.installed()) {
      mCiuHooked.store(true);
      if (gEngine) gEngine->note("ClientInstanceUpdate hooked");
    } else if (gEngine) {
      gEngine->note("CIU hook FAILED");
    }
  } else if (gEngine) {
    gEngine->note("CIU signature missing (update fallback active)");
  }
}

void FmodBridge::startWatcher() {
  if (mWatch.joinable()) return; // already installed (or installing)
  mStopWatch.store(false);
  mWatch = std::thread([this] { watchLoop(); });
}

void FmodBridge::stopWatcher() {
  mStopWatch.store(true);
  if (mWatch.joinable()) mWatch.join(); // waits out a poll/sleep tick
  mCiuHandle.reset();
  mUpdateHandle.reset();
  mListenerHandle.reset();
  mCiuHooked.store(false);
  if (mGameLib) {
    dlclose(mGameLib);
    mGameLib = nullptr;
  }
  if (mFmodLib) {
    dlclose(mFmodLib);
    mFmodLib = nullptr;
  }
  // mSystem/listener atomics + resolved API pointers stay valid: the game
  // keeps libfmod.so loaded for its own use.
}

class VoiceChatMod {
public:
  static VoiceChatMod &instance() {
    static VoiceChatMod mod;
    return mod;
  }

  VoiceChatMod() : mSelf(*ll::mod::NativeMod::current()) {}

  bool load() {
    mSelf.getLogger().info("Voice chat loaded");
    return true;
  }

  bool enable() {
    const bool moduleOk =
        pl::modmenu::ModuleBuilder(kModuleId, "Voice Chat")
            .modId(mSelf.getId())
            .description("Proximity voice chat over a UDP relay (FMOD 3D).")
            .defaultEnabled(true)
            .onToggle(onModuleToggle)
            .config(kVolumeKey, "Volume", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config(kRoomKey, "Room number (0 = off, 1-99)", pl::modmenu::ConfigType::SliderInt, "0", "0", "99")
            // Type 6 = text box in the launcher's Mod Menu (opens the keyboard).
            .config(kPinKey, "Room PIN (type with keyboard)", static_cast<pl::modmenu::ConfigType>(6), "", "", "")
            .config(kRangeKey, "Voice range in blocks", pl::modmenu::ConfigType::SliderInt, "32", "8", "64")
            .config(kSelfKey, "Hear your own voice (0=off, 1=on)", pl::modmenu::ConfigType::SliderInt, "0", "0", "1")
            .config("vol_1", "Player 1 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config("vol_2", "Player 2 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config("vol_3", "Player 3 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config("vol_4", "Player 4 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config("vol_5", "Player 5 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .config("vol_6", "Player 6 volume (0 = mute)", pl::modmenu::ConfigType::SliderInt, "100", "0", "200")
            .onConfigChanged(onConfigChanged)
            .registerModule();

    const bool micOk =
        moduleOk &&
        pl::modmenu::ButtonBuilder(kMicButtonId, "Voice Chat Mic Mute")
            .moduleId(kModuleId)
            .label("Mic")
            .behavior(pl::modmenu::ButtonBehavior::Toggle)
            .stylePreset(pl::modmenu::ButtonStylePreset::Accent)
            .styleColors(0xCC24282CU, 0xFFE04A4AU, 0x99E04A4AU) // red when muted
            .textColor(0xFFFFFFFFU)
            .activeTextColor(0xFFFFFFFFU)
            .svgIcon(kMicSvg)
            .onEvent(onButtonEvent)
            .registerButton();

    const bool deafenOk =
        moduleOk &&
        pl::modmenu::ButtonBuilder(kDeafenButtonId, "Voice Chat Deafen")
            .moduleId(kModuleId)
            .label("Deaf")
            .behavior(pl::modmenu::ButtonBehavior::Toggle)
            .stylePreset(pl::modmenu::ButtonStylePreset::Accent)
            .styleColors(0xCC24282CU, 0xFFE04A4AU, 0x99E04A4AU) // red when deafened
            .textColor(0xFFFFFFFFU)
            .activeTextColor(0xFFFFFFFFU)
            .svgIcon(kHeadphonesSvg)
            .onEvent(onButtonEvent)
            .registerButton();
    const bool buttonOk = micOk && deafenOk;

    if (!moduleOk || !buttonOk) {
      mSelf.getLogger().error("Mod Menu registration failed (module={} button={})",
                              moduleOk, buttonOk);
    }
    gEngine = &mEngine;
    mEngine.start();
    gBridge.startWatcher();
    return true;
  }

  bool disable() {
    mEngine.stop();
    gBridge.stopWatcher();
    unregisterMenu();
    return true;
  }

  bool unload() {
    mEngine.stop();
    gBridge.stopWatcher();
    unregisterMenu();
    return true;
  }

private:
  ll::mod::NativeMod &mSelf;
  VoiceEngine mEngine;

  void unregisterMenu() {
    pl::modmenu::unregisterButton(kMicButtonId);
    pl::modmenu::unregisterButton(kDeafenButtonId);
    pl::modmenu::unregisterModule(kModuleId);
  }

  static void onModuleToggle(std::string_view moduleId, bool enabled) {
    if (moduleId != kModuleId) return;
    instance().mEngine.note(std::string("module toggle: ") + (enabled ? "ON" : "OFF"));
    if (enabled) {
      instance().mEngine.start();
    } else {
      instance().mEngine.stop();
    }
  }

  static void onConfigChanged(std::string_view moduleId, std::string_view key,
                              std::string_view value) {
    if (moduleId != kModuleId) return;
    instance().mEngine.note("config " + std::string(key) + "=" + std::string(value));
    if (key == kRoomKey) {
      const int room = std::clamp(std::atoi(std::string(value).c_str()), 0, 99);
      instance().mEngine.setRoom(room);
    } else if (key == kPinKey) {
      instance().mEngine.setPin(sanitizePin(value));
    } else if (key == kRangeKey) {
      const int blocks = std::clamp(std::atoi(std::string(value).c_str()), 8, 64);
      instance().mEngine.setRange(static_cast<float>(blocks));
    } else if (key == kSelfKey) {
      instance().mEngine.setSelfHear(std::atoi(std::string(value).c_str()) != 0);
    } else if (key == kVolumeKey || (key.size() > 4 && key.substr(0, 4) == "vol_")) {
      const int percent = std::clamp(std::atoi(std::string(value).c_str()), 0, 200);
      if (key == kVolumeKey) {
        instance().mEngine.setVolume(percent / 100.0f);
      } else {
        const int id = std::atoi(std::string(key.substr(4)).c_str());
        instance().mEngine.setPeerVolume(id, percent / 100.0f);
      }
    }
  }

  static void onButtonEvent(std::string_view buttonId, pl::modmenu::ButtonEvent event,
                            float value) {
    if (event != pl::modmenu::ButtonEvent::StateChanged) return;
    if (buttonId == kMicButtonId) {
      instance().mEngine.setMuted(value > 0.5f);
    } else if (buttonId == kDeafenButtonId) {
      instance().mEngine.setDeafened(value > 0.5f);
    }
  }
};

} // namespace

PL_REGISTER_MOD(VoiceChatMod, VoiceChatMod::instance())
