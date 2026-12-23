#include <cstdint>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <windows.h>

#include "smsdk_ext.h"

extern "C" {
int SLBots_Open(const char* name, std::uint32_t epoch, std::uint32_t capacity) noexcept;
int SLBots_PublishObservation(const void* packet) noexcept;
int SLBots_TryReadAction(void* packet) noexcept;
int SLBots_PublishControl(const void* packet) noexcept;
int SLBots_TryReadControl(void* packet) noexcept;
std::uint32_t SLBots_GetHeartbeat() noexcept;
int SLBots_SwitchEpoch(std::uint32_t epoch) noexcept;
void SLBots_Abort() noexcept;
void SLBots_Close() noexcept;
std::uint32_t SLBotsGoal_GetAbi() noexcept;
std::uint32_t SLBotsGoal_GetCapabilities() noexcept;
int SLBotsGoal_Open(const char*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) noexcept;
int SLBotsGoal_PublishObservation(const void*) noexcept;
int SLBotsGoal_TryReadAction(void*) noexcept;
int SLBotsGoal_PublishControl(const void*) noexcept;
int SLBotsGoal_TryReadControl(void*) noexcept;
std::uint32_t SLBotsGoal_GetHeartbeat() noexcept;
int SLBotsGoal_SwitchEpoch(std::uint32_t) noexcept;
void SLBotsGoal_Abort() noexcept;
void SLBotsGoal_Close() noexcept;
int SLBotsGoal_SetPackageHash(const char*,std::uint32_t) noexcept;
int SLBotsGoal_PeerReady() noexcept;
int SLBotsGoal_HashFile(const char*,char*,std::uint32_t) noexcept;
}

namespace {

cell_t NativeSLBotsOpen(SourcePawn::IPluginContext* context, const cell_t* params) {
    char* name = nullptr;
    if (context->LocalToString(params[1], &name) != SP_ERROR_NONE) {
        return context->ThrowNativeError("name is not a valid string");
    }
    return SLBots_Open(
        name,
        static_cast<std::uint32_t>(params[2]),
        static_cast<std::uint32_t>(params[3]));
}

cell_t NativeSLBotsPublishObservation(
    SourcePawn::IPluginContext* context,
    const cell_t* params) {
    cell_t* packet = nullptr;
    if (context->LocalToPhysAddr(params[1], &packet) != SP_ERROR_NONE) {
        return context->ThrowNativeError("packet is not a valid array");
    }
    return SLBots_PublishObservation(packet);
}

cell_t NativeSLBotsTryReadAction(
    SourcePawn::IPluginContext* context,
    const cell_t* params) {
    cell_t* packet = nullptr;
    if (context->LocalToPhysAddr(params[1], &packet) != SP_ERROR_NONE) {
        return context->ThrowNativeError("packet is not a valid array");
    }
    return SLBots_TryReadAction(packet);
}

cell_t NativeSLBotsPublishControl(
    SourcePawn::IPluginContext* context,
    const cell_t* params) {
    cell_t* packet = nullptr;
    if (context->LocalToPhysAddr(params[1], &packet) != SP_ERROR_NONE) {
        return context->ThrowNativeError("packet is not a valid array");
    }
    return SLBots_PublishControl(packet);
}

cell_t NativeSLBotsTryReadControl(
    SourcePawn::IPluginContext* context,
    const cell_t* params) {
    cell_t* packet = nullptr;
    if (context->LocalToPhysAddr(params[1], &packet) != SP_ERROR_NONE) {
        return context->ThrowNativeError("packet is not a valid array");
    }
    return SLBots_TryReadControl(packet);
}

cell_t NativeSLBotsGetHeartbeat(SourcePawn::IPluginContext*, const cell_t*) {
    return static_cast<cell_t>(SLBots_GetHeartbeat());
}

cell_t NativeSLBotsSwitchEpoch(SourcePawn::IPluginContext*, const cell_t* params) {
    return SLBots_SwitchEpoch(static_cast<std::uint32_t>(params[1]));
}

cell_t NativeSLBotsAbort(SourcePawn::IPluginContext*, const cell_t*) {
    SLBots_Abort();
    return 0;
}

cell_t NativeSLBotsClose(SourcePawn::IPluginContext*, const cell_t*) {
    SLBots_Close();
    return 0;
}

cell_t NativeSLBotsGoalOpen(SourcePawn::IPluginContext* context, const cell_t* params) {
    char* name = nullptr;
    if (context->LocalToString(params[1], &name) != SP_ERROR_NONE)
        return context->ThrowNativeError("name is not a valid string");
    return SLBotsGoal_Open(name, static_cast<std::uint32_t>(params[2]),
        static_cast<std::uint32_t>(params[3]), static_cast<std::uint32_t>(params[4]),
        static_cast<std::uint32_t>(params[5]), static_cast<std::uint32_t>(params[6]));
}
cell_t GoalPacket(SourcePawn::IPluginContext* context, const cell_t* params, bool read, bool control) {
    cell_t* packet = nullptr;
    if (context->LocalToPhysAddr(params[1], &packet) != SP_ERROR_NONE)
        return context->ThrowNativeError("packet is not a valid array");
    if (control) return read ? SLBotsGoal_TryReadControl(packet) : SLBotsGoal_PublishControl(packet);
    return read ? SLBotsGoal_TryReadAction(packet) : SLBotsGoal_PublishObservation(packet);
}
cell_t NativeGoalObservation(SourcePawn::IPluginContext* c, const cell_t* p) { return GoalPacket(c, p, false, false); }
cell_t NativeGoalAction(SourcePawn::IPluginContext* c, const cell_t* p) { return GoalPacket(c, p, true, false); }
cell_t NativeGoalControlWrite(SourcePawn::IPluginContext* c, const cell_t* p) { return GoalPacket(c, p, false, true); }
cell_t NativeGoalControlRead(SourcePawn::IPluginContext* c, const cell_t* p) { return GoalPacket(c, p, true, true); }
cell_t NativeGoalAbi(SourcePawn::IPluginContext*, const cell_t*) { return static_cast<cell_t>(SLBotsGoal_GetAbi()); }
cell_t NativeGoalCaps(SourcePawn::IPluginContext*, const cell_t*) { return static_cast<cell_t>(SLBotsGoal_GetCapabilities()); }
cell_t NativeGoalHeartbeat(SourcePawn::IPluginContext*, const cell_t*) { return static_cast<cell_t>(SLBotsGoal_GetHeartbeat()); }
cell_t NativeGoalEpoch(SourcePawn::IPluginContext*, const cell_t* p) { return SLBotsGoal_SwitchEpoch(static_cast<std::uint32_t>(p[1])); }
cell_t NativeGoalAbort(SourcePawn::IPluginContext*, const cell_t*) { SLBotsGoal_Abort(); return 0; }
cell_t NativeGoalClose(SourcePawn::IPluginContext*, const cell_t*) { SLBotsGoal_Close(); return 0; }

cell_t NativeGoalPackage(SourcePawn::IPluginContext* c, const cell_t* p) {
    char* hex=nullptr;
    if (c->LocalToString(p[1],&hex)!=SP_ERROR_NONE) return c->ThrowNativeError("invalid package hash");
    return SLBotsGoal_SetPackageHash(hex,static_cast<std::uint32_t>(p[2]));
}
cell_t NativeGoalReady(SourcePawn::IPluginContext*, const cell_t*) { return SLBotsGoal_PeerReady(); }
cell_t NativeGoalHashFile(SourcePawn::IPluginContext* c, const cell_t* p) {
    char* path=nullptr; char hash[65]{};
    if (c->LocalToString(p[1],&path)!=SP_ERROR_NONE || p[3]<65) return 0;
    try {
        auto resolved = std::filesystem::u8path(path);
        if (!resolved.is_absolute()) resolved = std::filesystem::u8path(smutils->GetGamePath()) / resolved;
        const auto absolute = resolved.u8string();
        if (!SLBotsGoal_HashFile(absolute.c_str(),hash,65)) return 0;
    } catch (...) { return 0; }
    return c->StringToLocalUTF8(p[2],static_cast<std::size_t>(p[3]),hash,nullptr)==SP_ERROR_NONE ? 1 : 0;
}

template <typename Function>
Function VProfMethod(HMODULE module, const char* name) noexcept {
    const auto symbol=GetProcAddress(module,name);
    Function method=nullptr;
    static_assert(sizeof(method)==sizeof(symbol));
    std::memcpy(&method,&symbol,sizeof(method));
    return method;
}

cell_t NativeGoalFrameTime(SourcePawn::IPluginContext* c, const cell_t* p) {
    cell_t *milliseconds=nullptr,*frame=nullptr;
    if (c->LocalToPhysAddr(p[1],&milliseconds)!=SP_ERROR_NONE ||
        c->LocalToPhysAddr(p[2],&frame)!=SP_ERROR_NONE)
        return c->ThrowNativeError("invalid frame sample output");
    *milliseconds=0; *frame=0;
    // Call exported methods on opaque objects, with no private layout reads.
#if defined(_M_IX86)
    const auto module=GetModuleHandleW(L"tier0.dll");
    if (!module) return 0;
    using Enabled=bool (__thiscall *)(const void*);
    using ThreadId=unsigned int (__thiscall *)(void*);
    using Root=void* (__thiscall *)(void*);
    using Find=void* (__thiscall *)(void*,void*,const char*);
    using Count=int (__thiscall *)(void*);
    using Time=double (__thiscall *)(void*);
    static const auto enabled=VProfMethod<Enabled>(module,"?IsEnabled@CVProfile@@QBE_NXZ");
    static const auto thread=VProfMethod<ThreadId>(module,"?GetTargetThreadId@CVProfile@@QAEIXZ");
    static const auto root=VProfMethod<Root>(module,"?GetRoot@CVProfile@@QAEPAVCVProfNode@@XZ");
    static const auto find=VProfMethod<Find>(module,"?FindNode@CVProfile@@QAEPAVCVProfNode@@PAV2@PBD@Z");
    static const auto counter=VProfMethod<Count>(module,"?NumFramesSampled@CVProfile@@QAEHXZ");
    static const auto calls=VProfMethod<Count>(module,"?GetPrevCalls@CVProfNode@@QAEHXZ");
    static const auto time=VProfMethod<Time>(module,"?GetPrevTime@CVProfNode@@QAENXZ");
    if (!enabled || !thread || !root || !find || !counter || !calls || !time) return 0;
    const auto symbol=GetProcAddress(module,"g_VProfCurrentProfile");
    void* profile=nullptr;
    static_assert(sizeof(profile)==sizeof(symbol));
    std::memcpy(&profile,&symbol,sizeof(profile));
    if (!profile || !enabled(profile) || thread(profile)!=GetCurrentThreadId()) return 0;
    void* node=find(profile,root(profile),"CEngine::Frame");
    const int previous=counter(profile);
    if (!node || previous<=0 || calls(node)!=1) return 0;
    const double elapsed=time(node);
    if (!std::isfinite(elapsed) || elapsed<=0.0 || elapsed>60000.0) return 0;
    const auto ms=static_cast<float>(elapsed);
    static_assert(sizeof(ms)==sizeof(*milliseconds));
    std::memcpy(milliseconds,&ms,sizeof(ms));
    *frame=static_cast<cell_t>(previous);
    return 1;
#else
    return 0;
#endif
}

const sp_nativeinfo_t g_SLBotsNatives[] = {
    {"SLBotsGoal_ReadFrameTime",NativeGoalFrameTime},
    {"SLBotsGoal_SetPackageHash",NativeGoalPackage},
    {"SLBotsGoal_PeerReady",NativeGoalReady},
    {"SLBotsGoal_HashFile",NativeGoalHashFile},
    {"SLBots_Open", NativeSLBotsOpen},
    {"SLBots_PublishObservation", NativeSLBotsPublishObservation},
    {"SLBots_TryReadAction", NativeSLBotsTryReadAction},
    {"SLBots_PublishControl", NativeSLBotsPublishControl},
    {"SLBots_TryReadControl", NativeSLBotsTryReadControl},
    {"SLBots_GetHeartbeat", NativeSLBotsGetHeartbeat},
    {"SLBots_SwitchEpoch", NativeSLBotsSwitchEpoch},
    {"SLBots_Abort", NativeSLBotsAbort},
    {"SLBots_Close", NativeSLBotsClose},
    {"SLBotsGoal_GetAbi", NativeGoalAbi},
    {"SLBotsGoal_GetCapabilities", NativeGoalCaps},
    {"SLBotsGoal_Open", NativeSLBotsGoalOpen},
    {"SLBotsGoal_PublishObservation", NativeGoalObservation},
    {"SLBotsGoal_TryReadAction", NativeGoalAction},
    {"SLBotsGoal_PublishControl", NativeGoalControlWrite},
    {"SLBotsGoal_TryReadControl", NativeGoalControlRead},
    {"SLBotsGoal_GetHeartbeat", NativeGoalHeartbeat},
    {"SLBotsGoal_SwitchEpoch", NativeGoalEpoch},
    {"SLBotsGoal_Abort", NativeGoalAbort},
    {"SLBotsGoal_Close", NativeGoalClose},
    {nullptr, nullptr},
};

class SLBotsExtension final : public SDKExtension {
public:
    bool SDK_OnLoad(char*, size_t, bool) override {
        g_pShareSys->AddNatives(myself, g_SLBotsNatives);
        return true;
    }

    void SDK_OnUnload() override {
        SLBots_Close();
        SLBotsGoal_Close();
    }
};

}

SLBotsExtension g_SLBotsExtension;

SMEXT_LINK(&g_SLBotsExtension);
