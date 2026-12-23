#include "protocol.hpp"
#include "goal_protocol.hpp"

#include <windows.h>
#include <bcrypt.h>
#include <filesystem>
#include <fstream>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

using sl_bots::ipc::ProtocolHeaderV1;
using sl_bots::ipc::ControlEventV1;

constexpr std::uint32_t kRingMagic = 0x534C4252u;
constexpr std::uint32_t kRingVersion = 1;
constexpr std::uint32_t kDefaultCapacity = 64;
constexpr std::uint32_t kMaxCapacity = 1024;
constexpr int kOpenError = -1;
constexpr int kFullError = -2;
constexpr int kAbortedError = -3;
constexpr int kProtocolError = -4;

#pragma pack(push, 1)
struct RingHeaderV1 {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t capacity;
    std::uint32_t packet_size;
    volatile LONG64 write_index;
    volatile LONG64 read_index;
    volatile LONG epoch;
    volatile LONG aborted;
    volatile LONG64 heartbeat;
};
#pragma pack(pop)

static_assert(sizeof(RingHeaderV1) == 48);

std::uint64_t ReadCounter(const volatile LONG64* value) {
    return static_cast<std::uint64_t>(InterlockedCompareExchange64(
        const_cast<volatile LONG64*>(value), 0, 0));
}

std::uint32_t Crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t index = 0; index < size; ++index) {
        crc ^= data[index];
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = static_cast<std::uint32_t>(-
                static_cast<std::int32_t>(crc & 1u));
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

bool IsHeaderValid(
    const ProtocolHeaderV1& header,
    std::uint16_t expectedPacketSize) {
    return std::memcmp(header.magic, sl_bots::ipc::kProtocolMagic, sizeof(header.magic)) == 0 &&
        header.schema_version == sl_bots::ipc::kSchemaVersion &&
        header.record_size == expectedPacketSize &&
        header.bot_count <= sl_bots::ipc::kMaxBots &&
        header.reserved == 0;
}

bool IsPacketValid(
    const std::uint8_t* packet,
    std::size_t packetSize,
    std::uint16_t expectedPacketSize) {
    if (packet == nullptr || packetSize != expectedPacketSize || packetSize < sizeof(ProtocolHeaderV1)) {
        return false;
    }
    const auto* header = reinterpret_cast<const ProtocolHeaderV1*>(packet);
    if (!IsHeaderValid(*header, expectedPacketSize)) {
        return false;
    }
    ProtocolHeaderV1 headerWithoutCrc = *header;
    const std::uint32_t checksum = headerWithoutCrc.crc32;
    headerWithoutCrc.crc32 = 0;
    std::vector<std::uint8_t> crcInput(packetSize);
    std::memcpy(crcInput.data(), &headerWithoutCrc, sizeof(headerWithoutCrc));
    std::memcpy(
        crcInput.data() + sizeof(headerWithoutCrc),
        packet + sizeof(headerWithoutCrc),
        packetSize - sizeof(headerWithoutCrc));
    return checksum == Crc32(crcInput.data(), crcInput.size());
}

bool IsControlPacketValid(const std::uint8_t* packet, std::size_t packetSize) {
    if (packet == nullptr || packetSize != sl_bots::ipc::kControlEventSize) {
        return false;
    }
    const auto* event = reinterpret_cast<const ControlEventV1*>(packet);
    if (std::memcmp(event->magic, sl_bots::ipc::kControlMagic, sizeof(event->magic)) != 0 ||
        event->schema_version != sl_bots::ipc::kControlSchemaVersion ||
        event->event_type == 0 || event->event_type > 14 ||
        event->reserved[0] != 0 || event->reserved[1] != 0) {
        return false;
    }
    ControlEventV1 eventWithoutCrc = *event;
    const std::uint32_t checksum = eventWithoutCrc.crc32;
    eventWithoutCrc.crc32 = 0;
    return checksum == Crc32(
        reinterpret_cast<const std::uint8_t*>(&eventWithoutCrc),
        sizeof(eventWithoutCrc));
}

std::wstring Utf8ToWide(const char* value) {
    if (value == nullptr || value[0] == '\0') {
        return {};
    }
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value, -1, nullptr, 0);
    if (length <= 0) {
        return {};
    }
    std::wstring result(static_cast<std::size_t>(length), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value, -1, result.data(), length) <= 0) {
        return {};
    }
    result.pop_back();
    return result;
}

class SharedRing final {
public:
    SharedRing() = default;
    SharedRing(const SharedRing&) = delete;
    SharedRing& operator=(const SharedRing&) = delete;

    ~SharedRing() { Close(); }

    bool Open(
        const std::wstring& name,
        std::uint32_t epoch,
        std::uint32_t capacity,
        std::uint32_t packetSize) {
        Close();
        if (name.empty() || capacity == 0 || capacity > kMaxCapacity || packetSize == 0) {
            return false;
        }
        const std::uint64_t mappingSize = sizeof(RingHeaderV1) +
            static_cast<std::uint64_t>(capacity) * packetSize;
        if (mappingSize > std::numeric_limits<DWORD>::max()) {
            return false;
        }
        mapping_ = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            nullptr,
            PAGE_READWRITE,
            0,
            static_cast<DWORD>(mappingSize),
            name.c_str());
        if (mapping_ == nullptr) {
            return false;
        }
        const bool created = GetLastError() != ERROR_ALREADY_EXISTS;
        view_ = static_cast<std::uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, 0));
        if (view_ == nullptr) {
            Close();
            return false;
        }
        header_ = reinterpret_cast<RingHeaderV1*>(view_);
        if (created) {
            std::memset(view_, 0, static_cast<std::size_t>(mappingSize));
            header_->magic = kRingMagic;
            header_->version = kRingVersion;
            header_->capacity = capacity;
            header_->packet_size = packetSize;
            header_->epoch = static_cast<LONG>(epoch);
            header_->heartbeat = static_cast<LONG64>(GetTickCount64());
        } else if (header_->magic != kRingMagic ||
                   header_->version != kRingVersion ||
                   header_->capacity != capacity ||
                   header_->packet_size != packetSize) {
            Close();
            return false;
        }
        if (static_cast<std::uint32_t>(header_->epoch) != epoch) {
            Close();
            return false;
        }
        const std::wstring eventName = name + L"_data";
        dataEvent_ = CreateEventW(nullptr, FALSE, FALSE, eventName.c_str());
        if (dataEvent_ == nullptr) { Close(); return false; }
        return true;
    }

    void Close() {
        if (dataEvent_ != nullptr) {
            CloseHandle(dataEvent_);
            dataEvent_ = nullptr;
        }
        header_ = nullptr;
        if (view_ != nullptr) {
            UnmapViewOfFile(view_);
            view_ = nullptr;
        }
        if (mapping_ != nullptr) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
    }

    int Write(const void* packet, std::size_t packetSize) {
        if (!Ready() || packet == nullptr || packetSize != header_->packet_size) {
            return kOpenError;
        }
        if (header_->aborted != 0) {
            return kAbortedError;
        }
        const std::uint64_t writeIndex = ReadCounter(&header_->write_index);
        const std::uint64_t readIndex = ReadCounter(&header_->read_index);
        if (writeIndex - readIndex >= header_->capacity) {
            return kFullError;
        }
        std::uint8_t* slot = Slot(writeIndex);
        std::memcpy(slot, packet, packetSize);
        MemoryBarrier();
        InterlockedExchange64(&header_->write_index, static_cast<LONG64>(writeIndex + 1));
        SetEvent(dataEvent_);
        InterlockedExchange64(&header_->heartbeat, static_cast<LONG64>(GetTickCount64()));
        return 1;
    }

    int Read(void* packet, std::size_t packetSize) {
        if (!Ready() || packet == nullptr || packetSize != header_->packet_size) {
            return kOpenError;
        }
        if (header_->aborted != 0) {
            return kAbortedError;
        }
        const std::uint64_t writeIndex = ReadCounter(&header_->write_index);
        const std::uint64_t readIndex = ReadCounter(&header_->read_index);
        if (writeIndex == readIndex) {
            return 0;
        }
        MemoryBarrier();
        std::memcpy(packet, Slot(readIndex), packetSize);
        InterlockedExchange64(&header_->read_index, static_cast<LONG64>(readIndex + 1));
        InterlockedExchange64(&header_->heartbeat, static_cast<LONG64>(GetTickCount64()));
        return 1;
    }

    void Abort() {
        if (Ready()) {
            InterlockedExchange(&header_->aborted, 1);
            SetEvent(dataEvent_);
            InterlockedExchange64(&header_->heartbeat, static_cast<LONG64>(GetTickCount64()));
        }
    }

    bool SwitchEpoch(std::uint32_t epoch) {
        if (!Ready()) {
            return false;
        }
        InterlockedExchange64(&header_->write_index, 0);
        InterlockedExchange64(&header_->read_index, 0);
        InterlockedExchange(&header_->epoch, static_cast<LONG>(epoch));
        InterlockedExchange(&header_->aborted, 0);
        SetEvent(dataEvent_);
        InterlockedExchange64(&header_->heartbeat, static_cast<LONG64>(GetTickCount64()));
        return true;
    }

    std::uint64_t Heartbeat() const {
        return Ready() ? ReadCounter(&header_->heartbeat) : 0;
    }

private:
    bool Ready() const { return mapping_ != nullptr && view_ != nullptr && header_ != nullptr; }

    std::uint8_t* Slot(std::uint64_t index) const {
        const std::uint64_t offset = sizeof(RingHeaderV1) +
            (index % header_->capacity) * header_->packet_size;
        return view_ + offset;
    }

    HANDLE mapping_ = nullptr;
    HANDLE dataEvent_ = nullptr;
    std::uint8_t* view_ = nullptr;
    RingHeaderV1* header_ = nullptr;
};

class Transport final {
public:
    int Open(const char* name, std::uint32_t epoch, std::uint32_t capacity) {
        const std::wstring base = Utf8ToWide(name);
        if (base.empty() || capacity == 0 || capacity > kMaxCapacity) {
            return kOpenError;
        }
        const std::wstring observationName = base + L"_obs_v1";
        const std::wstring actionName = base + L"_act_v1";
        const std::wstring controlName = base + L"_ctl_v1";
        if (!observations_.Open(
                observationName,
                epoch,
                capacity,
                sl_bots::ipc::kObservationPacketSize) ||
            !actions_.Open(actionName, epoch, capacity, sl_bots::ipc::kActionPacketSize) ||
            !control_.Open(controlName, epoch, capacity, sl_bots::ipc::kControlEventSize)) {
            Close();
            return kOpenError;
        }
        return 1;
    }

    void Close() {
        observations_.Close();
        actions_.Close();
        control_.Close();
    }

    int PublishObservation(const void* packet, std::size_t packetSize) {
        if (!IsPacketValid(
                static_cast<const std::uint8_t*>(packet),
                packetSize,
                sl_bots::ipc::kObservationPacketSize)) {
            return kProtocolError;
        }
        return observations_.Write(packet, packetSize);
    }

    int TryReadAction(void* packet, std::size_t packetSize) {
        if (packet == nullptr || packetSize != sl_bots::ipc::kActionPacketSize) {
            return kProtocolError;
        }
        std::array<std::uint8_t, sl_bots::ipc::kActionPacketSize> local{};
        const int result = actions_.Read(local.data(), local.size());
        if (result <= 0) {
            return result;
        }
        if (!IsPacketValid(local.data(), local.size(), sl_bots::ipc::kActionPacketSize)) {
            return kProtocolError;
        }
        std::memcpy(packet, local.data(), local.size());
        return 1;
    }

    int PublishControl(const void* packet, std::size_t packetSize) {
        if (!IsControlPacketValid(static_cast<const std::uint8_t*>(packet), packetSize)) {
            return kProtocolError;
        }
        return control_.Write(packet, packetSize);
    }

    int TryReadControl(void* packet, std::size_t packetSize) {
        if (packet == nullptr || packetSize != sl_bots::ipc::kControlEventSize) {
            return kProtocolError;
        }
        std::array<std::uint8_t, sl_bots::ipc::kControlEventSize> local{};
        const int result = control_.Read(local.data(), local.size());
        if (result <= 0) {
            return result;
        }
        if (!IsControlPacketValid(local.data(), local.size())) {
            return kProtocolError;
        }
        std::memcpy(packet, local.data(), local.size());
        return 1;
    }

    int SwitchEpoch(std::uint32_t epoch) {
        return observations_.SwitchEpoch(epoch) && actions_.SwitchEpoch(epoch) &&
                control_.SwitchEpoch(epoch) ? 1 : kOpenError;
    }

    void Abort() {
        observations_.Abort();
        actions_.Abort();
        control_.Abort();
    }

    std::uint64_t Heartbeat() const {
        return std::max(
            std::max(observations_.Heartbeat(), actions_.Heartbeat()),
            control_.Heartbeat());
    }

private:
    SharedRing observations_;
    SharedRing actions_;
    SharedRing control_;
};

struct GoalReadyV4 {
    std::uint32_t magic, version, abi, schema;
    volatile LONG epoch, generation, server_ready, peer_ready;
    std::uint8_t expected_hash[32], peer_hash[32];
};
static_assert(sizeof(GoalReadyV4)==96);
std::array<std::uint8_t,32> g_packageHash{};
std::uint32_t g_packageGeneration=0;
bool g_packageRegistered=false;

bool ParseFullHash(const char* hex, std::array<std::uint8_t,32>& output) {
    if (!hex || std::strlen(hex)!=64) return false;
    for (std::size_t i=0;i<32;++i) {
        unsigned value=0;
        for (std::size_t j=0;j<2;++j) {
            const char c=hex[2*i+j];
            if (c>='0' && c<='9') value=value*16+static_cast<unsigned>(c-'0');
            else if (c>='a' && c<='f') value=value*16+static_cast<unsigned>(c-'a'+10);
            else return false;
        }
        output[i]=static_cast<std::uint8_t>(value);
    }
    return true;
}

class GoalTransport final {
public:
    ~GoalTransport() { Close(); }
    int Open(const char* name, std::uint32_t epoch, std::uint32_t capacity,
             std::uint32_t schema, std::uint32_t abi, std::uint32_t capabilities) {
        if (schema != 2 || abi != 4 || capabilities != 31) return kProtocolError;
        const auto base = Utf8ToWide(name);
        if (base.empty() || capacity == 0 || capacity > kMaxCapacity) return kOpenError;
        epochMutex_=CreateMutexW(nullptr,FALSE,(base+L"_epoch_v4").c_str());
        if (!epochMutex_) return kOpenError;
        if (!observations_.Open(base + L"_obs_v2", epoch, capacity, sl_bots::ipc::kGoalObservationPacketSize) ||
            !actions_.Open(base + L"_act_v2", epoch, capacity, sl_bots::ipc::kGoalActionPacketSize) ||
            !control_.Open(base + L"_ctl_v1", epoch, capacity, sl_bots::ipc::kControlEventSize)) {
            Close(); return kOpenError;
        }
        epoch_ = epoch;
        mapping_=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,96,(base+L"_ready_v4").c_str());
        if (!mapping_) { Close(); return kOpenError; }
        ready_=static_cast<GoalReadyV4*>(MapViewOfFile(mapping_,FILE_MAP_ALL_ACCESS,0,0,96));
        if (!ready_) { Close(); return kOpenError; }
        InterlockedExchange(&ready_->server_ready,0); InterlockedExchange(&ready_->peer_ready,0);
        std::memset(ready_,0,sizeof(*ready_));
        ready_->magic=0x534C4734u; ready_->version=4; ready_->abi=4; ready_->schema=2;
        ready_->epoch=static_cast<LONG>(epoch);
        ready_->generation=static_cast<LONG>(g_packageGeneration);
        std::memcpy(ready_->expected_hash,g_packageHash.data(),32);
        InterlockedExchange(&ready_->server_ready,g_packageRegistered ? 1 : 0);
        return 1;
    }
    void Close() {
        if (ready_) {
            InterlockedExchange(&ready_->server_ready,0); InterlockedExchange(&ready_->peer_ready,0);
            UnmapViewOfFile(ready_); ready_=nullptr;
        }
        if (mapping_) { CloseHandle(mapping_); mapping_=nullptr; }
        observations_.Close(); actions_.Close(); control_.Close();
        if (epochMutex_) { CloseHandle(epochMutex_); epochMutex_=nullptr; }
    }
    int PeerReady() const {
        return ready_ && ready_->server_ready==1 && ready_->peer_ready==1 &&
            ready_->epoch==static_cast<LONG>(epoch_) &&
            ready_->generation==static_cast<LONG>(g_packageGeneration) &&
            std::memcmp(ready_->expected_hash,ready_->peer_hash,32)==0 ? 1 : 0;
    }
    int PublishObservation(const void* packet) {
        const auto* bytes = static_cast<const std::uint8_t*>(packet);
        if (!Valid(bytes, sl_bots::ipc::kGoalObservationPacketSize, 512)) return kProtocolError;
        return observations_.Write(packet, sl_bots::ipc::kGoalObservationPacketSize);
    }
    int TryReadAction(void* packet) {
        if (packet == nullptr) return kProtocolError;
        std::array<std::uint8_t, sl_bots::ipc::kGoalActionPacketSize> local{};
        const int result = actions_.Read(local.data(), local.size());
        if (result <= 0) return result;
        if (!Valid(local.data(), local.size(), 128)) return kProtocolError;
        std::memcpy(packet, local.data(), local.size());
        return 1;
    }
    int PublishControl(const void* packet) {
        if (!IsControlPacketValid(static_cast<const std::uint8_t*>(packet), sl_bots::ipc::kControlEventSize))
            return kProtocolError;
        return control_.Write(packet, sl_bots::ipc::kControlEventSize);
    }
    int TryReadControl(void* packet) {
        if (packet == nullptr) return kProtocolError;
        std::array<std::uint8_t, sl_bots::ipc::kControlEventSize> local{};
        const int result = control_.Read(local.data(), local.size());
        if (result <= 0) return result;
        if (!IsControlPacketValid(local.data(), local.size())) return kProtocolError;
        std::memcpy(packet, local.data(), local.size());
        return 1;
    }
    int SwitchEpoch(std::uint32_t epoch) {
        if (ready_) {
            InterlockedExchange(&ready_->server_ready,2); // Switching; no queue epoch is committed yet.
            InterlockedExchange(&ready_->peer_ready,0);
        }
        const DWORD acquired=epochMutex_ ? WaitForSingleObject(epochMutex_,1) : WAIT_FAILED;
        if (acquired!=WAIT_OBJECT_0 && acquired!=WAIT_ABANDONED) {
            if (ready_) InterlockedExchange(&ready_->server_ready,0);
            return kOpenError;
        }
        if (!observations_.SwitchEpoch(epoch) || !actions_.SwitchEpoch(epoch) || !control_.SwitchEpoch(epoch)) {
            if (ready_) InterlockedExchange(&ready_->server_ready,0);
            ReleaseMutex(epochMutex_);
            return kOpenError;
        }
        epoch_ = epoch;
        if (ready_) {
            InterlockedExchange(&ready_->epoch,static_cast<LONG>(epoch));
            InterlockedExchange(&ready_->server_ready,1); // Publish the complete three-queue epoch last.
        }
        ReleaseMutex(epochMutex_);
        return 1;
    }
    void Abort() {
        if (ready_) InterlockedExchange(&ready_->peer_ready,0);
        observations_.Abort(); actions_.Abort(); control_.Abort();
    }
    std::uint64_t Heartbeat() const {
        return std::max(std::max(observations_.Heartbeat(), actions_.Heartbeat()), control_.Heartbeat());
    }
private:
    bool Valid(const std::uint8_t* bytes, std::size_t size, std::uint16_t recordSize) const {
        return sl_bots::ipc::IsGoalPacketValid(bytes, size, recordSize) &&
            reinterpret_cast<const ProtocolHeaderV1*>(bytes)->epoch == epoch_;
    }
    std::uint32_t epoch_ = 0;
    HANDLE mapping_=nullptr;
    HANDLE epochMutex_=nullptr;
    GoalReadyV4* ready_=nullptr;
    SharedRing observations_, actions_, control_;
};

std::mutex g_mutex;
std::unique_ptr<Transport> g_transport;
std::unique_ptr<GoalTransport> g_goalTransport;

Transport* CurrentTransport() {
    return g_transport.get();
}

}

extern "C" {

__declspec(dllexport) int SLBots_Open(
    const char* name,
    std::uint32_t epoch,
    std::uint32_t capacity) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto transport = std::make_unique<Transport>();
    if (transport->Open(name, epoch, capacity == 0 ? kDefaultCapacity : capacity) < 0) {
        return kOpenError;
    }
    g_transport = std::move(transport);
    return 1;
}

__declspec(dllexport) int SLBots_PublishObservation(const void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? kOpenError : CurrentTransport()->PublishObservation(
        packet,
        sl_bots::ipc::kObservationPacketSize);
}

__declspec(dllexport) int SLBots_TryReadAction(void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? kOpenError : CurrentTransport()->TryReadAction(
        packet,
        sl_bots::ipc::kActionPacketSize);
}

__declspec(dllexport) int SLBots_PublishControl(const void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? kOpenError : CurrentTransport()->PublishControl(
        packet,
        sl_bots::ipc::kControlEventSize);
}

__declspec(dllexport) int SLBots_TryReadControl(void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? kOpenError : CurrentTransport()->TryReadControl(
        packet,
        sl_bots::ipc::kControlEventSize);
}

__declspec(dllexport) std::uint32_t SLBots_GetHeartbeat() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? 0 : static_cast<std::uint32_t>(CurrentTransport()->Heartbeat());
}

__declspec(dllexport) int SLBots_SwitchEpoch(std::uint32_t epoch) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return CurrentTransport() == nullptr ? kOpenError : CurrentTransport()->SwitchEpoch(epoch);
}

__declspec(dllexport) void SLBots_Abort() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (CurrentTransport() != nullptr) {
        CurrentTransport()->Abort();
    }
}

__declspec(dllexport) void SLBots_Close() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (CurrentTransport() != nullptr) {
        CurrentTransport()->Close();
        g_transport.reset();
    }
}

}

extern "C" {
__declspec(dllexport) std::uint32_t SLBotsGoal_GetAbi() noexcept { return 4; }
__declspec(dllexport) std::uint32_t SLBotsGoal_GetCapabilities() noexcept { return 31; }
__declspec(dllexport) int SLBotsGoal_Open(const char* name, std::uint32_t epoch,
    std::uint32_t capacity, std::uint32_t schema, std::uint32_t abi, std::uint32_t caps) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_goalTransport.reset();
    auto transport = std::make_unique<GoalTransport>();
    const int result = transport->Open(name, epoch, capacity == 0 ? kDefaultCapacity : capacity, schema, abi, caps);
    if (result < 0) return result;
    g_goalTransport = std::move(transport); return 1;
}
__declspec(dllexport) int SLBotsGoal_PublishObservation(const void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->PublishObservation(packet) : kOpenError;
}
__declspec(dllexport) int SLBotsGoal_TryReadAction(void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->TryReadAction(packet) : kOpenError;
}
__declspec(dllexport) int SLBotsGoal_PublishControl(const void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->PublishControl(packet) : kOpenError;
}
__declspec(dllexport) int SLBotsGoal_TryReadControl(void* packet) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->TryReadControl(packet) : kOpenError;
}
__declspec(dllexport) int SLBotsGoal_SwitchEpoch(std::uint32_t epoch) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->SwitchEpoch(epoch) : kOpenError;
}
__declspec(dllexport) std::uint32_t SLBotsGoal_GetHeartbeat() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? static_cast<std::uint32_t>(g_goalTransport->Heartbeat()) : 0;
}
__declspec(dllexport) void SLBotsGoal_Abort() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_goalTransport) g_goalTransport->Abort();
}
__declspec(dllexport) void SLBotsGoal_Close() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_goalTransport.reset();
}
}


extern "C" {
__declspec(dllexport) int SLBotsGoal_SetPackageHash(const char* hex, std::uint32_t generation) noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_goalTransport.reset(); g_packageRegistered=false;
    std::array<std::uint8_t,32> digest{};
    if (!ParseFullHash(hex,digest) || generation>0x7FFFFFFFu) return kProtocolError;
    g_packageHash=digest; g_packageGeneration=generation; g_packageRegistered=true; return 1;
}
__declspec(dllexport) int SLBotsGoal_PeerReady() noexcept {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_goalTransport ? g_goalTransport->PeerReady() : 0;
}
__declspec(dllexport) int SLBotsGoal_HashFile(const char* path, char* output, std::uint32_t size) noexcept {
    if (!path || !output || size<65) return 0;
    output[0]=0;
    struct Handles {
        BCRYPT_ALG_HANDLE provider=nullptr;
        BCRYPT_HASH_HANDLE hash=nullptr;
        std::vector<std::uint8_t> object;
        ~Handles() {
            if (hash) BCryptDestroyHash(hash);
            if (provider) BCryptCloseAlgorithmProvider(provider,0);
        }
    } handles;
    try {
        const auto wide=Utf8ToWide(path);
        if (wide.empty()) return 0;
        std::ifstream file(std::filesystem::path(wide),std::ios::binary);
        if (!file) return 0;
        if (BCryptOpenAlgorithmProvider(&handles.provider,BCRYPT_SHA256_ALGORITHM,nullptr,0)<0) return 0;
        DWORD objectSize=0,received=0;
        if (BCryptGetProperty(handles.provider,BCRYPT_OBJECT_LENGTH,reinterpret_cast<PUCHAR>(&objectSize),
                              sizeof(objectSize),&received,0)<0) return 0;
        handles.object.resize(objectSize);
        std::vector<std::uint8_t> buffer(65536);
        if (BCryptCreateHash(handles.provider,&handles.hash,handles.object.data(),objectSize,nullptr,0,0)<0) return 0;
        while (file) {
            file.read(reinterpret_cast<char*>(buffer.data()),static_cast<std::streamsize>(buffer.size()));
            const auto count=file.gcount();
            if (count>0 && BCryptHashData(handles.hash,buffer.data(),static_cast<ULONG>(count),0)<0) return 0;
        }
        if (!file.eof()) return 0;
        std::array<std::uint8_t,32> digest{};
        if (BCryptFinishHash(handles.hash,digest.data(),static_cast<ULONG>(digest.size()),0)<0) return 0;
        constexpr char digits[]="0123456789abcdef";
        for (std::size_t i=0;i<digest.size();++i) {
            output[2*i]=digits[digest[i]>>4]; output[2*i+1]=digits[digest[i]&15];
        }
        output[64]=0; return 1;
    } catch (...) { return 0; }
}
}
