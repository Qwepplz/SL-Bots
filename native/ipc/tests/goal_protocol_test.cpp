#include "../goal_protocol.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#include <windows.h>
#include <thread>

extern "C" {
int SLBotsGoal_Open(const char*, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) noexcept;
std::uint32_t SLBotsGoal_GetAbi() noexcept;
std::uint32_t SLBotsGoal_GetCapabilities() noexcept;
int SLBotsGoal_PublishObservation(const void*) noexcept;
int SLBotsGoal_TryReadAction(void*) noexcept;
int SLBotsGoal_SwitchEpoch(std::uint32_t) noexcept;
void SLBotsGoal_Close() noexcept;
int SLBotsGoal_SetPackageHash(const char*, std::uint32_t) noexcept;
int SLBotsGoal_PeerReady() noexcept;
int SLBotsGoal_HashFile(const char*, char*, std::uint32_t) noexcept;
}

using namespace sl_bots::ipc;

void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<std::uint8_t> Hex(const std::string& text) {
    Check(text.size() % 2 == 0, "odd hex size");
    std::vector<std::uint8_t> result;
    for (std::size_t i = 0; i < text.size(); i += 2)
        result.push_back(static_cast<std::uint8_t>(std::stoul(text.substr(i, 2), nullptr, 16)));
    return result;
}

std::vector<std::uint8_t> Packet(const std::vector<std::uint8_t>& record, int count) {
    const auto size = static_cast<std::uint16_t>(36 + 10 * record.size());
    std::vector<std::uint8_t> result(size);
    ProtocolHeaderV1 h{};
    std::memcpy(h.magic, kGoalProtocolMagic, 8);
    h.schema_version = 2;
    h.record_size = size;
    h.epoch = 7; h.server_tick = 11; h.bot_count = static_cast<std::uint16_t>(count);
    h.write_sequence = 19;
    std::memcpy(result.data(), &h, 36);
    for (int i = 0; i < count; ++i)
        std::memcpy(result.data() + 36 + i * record.size(), record.data(), record.size());
    reinterpret_cast<ProtocolHeaderV1*>(result.data())->crc32 = GoalCrc32(result.data(), result.size());
    return result;
}

int main(int argc, char** argv) {
    try {
        Check(argc == 2, "expected common golden hex fixture");
        std::ifstream file(argv[1]);
        std::string line;
        Check(static_cast<bool>(std::getline(file, line)), "missing observation golden");
        const auto observation = Hex(line);
        Check(static_cast<bool>(std::getline(file, line)), "missing request golden");
        const auto request = Hex(line);
        Check(observation.size() == 512 && request.size() == 128, "wire sizes");
        GoalObservationV2 o{}; GoalExecutionRequestV2 r{};
        std::memcpy(&o, observation.data(), 512);
        std::memcpy(&r, request.data(), 128);
        Check(o.userid == 101 && o.life_id == 2 && o.nav_area_id == 127, "observation offsets");
        Check(o.bomb_position[0] == -1000 && o.self_velocity_world[0] == -20, "observation float fields");
        Check(r.userid == 101 && r.generation == 3 && r.task_id == 9, "request identity offsets");
        Check(r.move_world_x == 300 && r.move_world_y == -200 && r.desired_yaw == -170, "request floats");
        Check(IsGoalObservationValid(o) && IsGoalRequestValid(r), "golden records invalid");
        for (int count : {1, 10}) {
            auto op = Packet(observation, count), rp = Packet(request, count);
            Check(IsGoalPacketValid(op.data(), op.size(), 512), "observation packet");
            Check(IsGoalPacketValid(rp.data(), rp.size(), 128), "request packet");
            rp[40] ^= 1;
            Check(!IsGoalPacketValid(rp.data(), rp.size(), 128), "bad CRC accepted");
        }
        auto bad = r; bad.task_kind = 6;
        Check(!IsGoalRequestValid(bad), "unknown task accepted");
        bad = r; bad.flags = 0x80000000u;
        Check(!IsGoalRequestValid(bad), "unknown flags accepted");
        bad = r; bad.reserved[0] = 1;
        Check(!IsGoalRequestValid(bad), "reserved accepted");
        bad = r; bad.source_tick = 10;
        Check(!IsGoalRequestValid(bad), "source freshness accepted");
        auto bo = o; bo.context_valid_mask = 0;
        Check(!IsGoalObservationValid(bo), "masked fields leaked");
        const auto name = std::string("Local\\SLBotsGoalTest_") + std::to_string(GetCurrentProcessId());
        Check(SLBotsGoal_GetAbi() == 4 && SLBotsGoal_GetCapabilities() == 31, "capabilities");
        Check(SLBotsGoal_PublishObservation(nullptr) < 0, "no handshake accepted");
        Check(SLBotsGoal_Open(name.c_str(), 7, 4, 1, 4, 31) < 0, "V1 handshake accepted");
        Check(SLBotsGoal_Open(name.c_str(), 7, 4, 2, 3, 31) < 0, "old ABI accepted");
        Check(SLBotsGoal_Open(name.c_str(), 7, 4, 2, 4, 63) < 0, "unknown capability accepted");
        Check(SLBotsGoal_SetPackageHash("short", 3) < 0, "short package hash");
        const std::string digest(64, 'a');
        Check(SLBotsGoal_SetPackageHash(digest.c_str(), 3) == 1, "package hash registration");
        char fileHash[65]{};
        Check(SLBotsGoal_HashFile(argv[1], fileHash, 65) == 1 &&
            std::string(fileHash)=="7e02ec33219807c4f783a64c65cca2e73050ffa2f683abc769a3a5df9c89b21e", "file SHA256");
        Check(SLBotsGoal_Open(name.c_str(), 7, 4, 2, 4, 31) == 1, "V2 open");
        HANDLE readyMapping=OpenFileMappingA(FILE_MAP_ALL_ACCESS,FALSE,(name+"_ready_v4").c_str());
        Check(readyMapping!=nullptr,"full hash metadata mapping");
        auto ready=static_cast<std::uint8_t*>(MapViewOfFile(readyMapping,FILE_MAP_ALL_ACCESS,0,0,96));
        Check(ready!=nullptr && *reinterpret_cast<std::uint32_t*>(ready+20)==3,"generation metadata");
        Check(!SLBotsGoal_PeerReady(),"peer ready before hash confirmation");
        InterlockedExchange(reinterpret_cast<LONG*>(ready+28),1);
        Check(!SLBotsGoal_PeerReady(),"wrong full SHA accepted");
        std::memcpy(ready+64,ready+32,32);
        Check(SLBotsGoal_PeerReady()==1,"matching peer hash not accepted");
        auto op = Packet(observation, 1), rp = Packet(request, 1);
        Check(SLBotsGoal_PublishObservation(op.data()) == 1, "native observation write");
        HANDLE ctl = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, (name + "_ctl_v1").c_str());
        Check(ctl != nullptr, "control_v1 missing"); CloseHandle(ctl);
        HANDLE mapping = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, (name + "_act_v2").c_str());
        Check(mapping != nullptr, "action_v2 missing");
        auto view = static_cast<std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
        Check(view != nullptr, "action view");
        Check(*reinterpret_cast<std::uint32_t*>(view + 12) == rp.size(), "action mapping size");
        std::memcpy(view + 48, rp.data(), rp.size());
        InterlockedExchange64(reinterpret_cast<LONG64*>(view + 16), 1);
        std::vector<std::uint8_t> received(rp.size());
        Check(SLBotsGoal_TryReadAction(received.data()) == 1 && received == rp, "native action read");
        rp[40] ^= 1;
        std::memcpy(view + 48 + rp.size(), rp.data(), rp.size());
        InterlockedExchange64(reinterpret_cast<LONG64*>(view + 16), 2);
        Check(SLBotsGoal_TryReadAction(received.data()) < 0, "native corrupt action accepted");
        HANDLE epochMutex=OpenMutexA(SYNCHRONIZE|MUTEX_MODIFY_STATE,FALSE,(name+"_epoch_v4").c_str());
        Check(epochMutex!=nullptr,"epoch mutex missing");
        HANDLE entered=CreateEventW(nullptr,TRUE,FALSE,nullptr), release=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        Check(entered!=nullptr && release!=nullptr,"epoch mutex fixture events");
        std::thread consumer([&] {
            WaitForSingleObject(epochMutex,INFINITE); SetEvent(entered);
            WaitForSingleObject(release,INFINITE); ReleaseMutex(epochMutex);
        });
        const auto signalled=WaitForSingleObject(entered,1000);
        const int contended=SLBotsGoal_SwitchEpoch(8);
        const auto failedState=*reinterpret_cast<std::uint32_t*>(ready+24);
        const auto retainedEpoch=*reinterpret_cast<std::uint32_t*>(view+32);
        SetEvent(release); consumer.join();
        CloseHandle(entered); CloseHandle(release); CloseHandle(epochMutex);
        Check(signalled==WAIT_OBJECT_0 && contended<0 && failedState==0 && retainedEpoch==7,
            "contended reset did not fail closed without changing cursors");
        Check(SLBotsGoal_SwitchEpoch(8) == 1, "epoch reset");
        Check(!SLBotsGoal_PeerReady(),"epoch reset retained peer readiness");
        Check(*reinterpret_cast<std::uint32_t*>(ready+24)==1 &&
            *reinterpret_cast<std::uint32_t*>(ready+16)==8,"epoch commit metadata");
        for (const char* suffix : {"_obs_v2","_act_v2","_ctl_v1"}) {
            HANDLE ringMapping=OpenFileMappingA(FILE_MAP_READ,FALSE,(name+suffix).c_str());
            Check(ringMapping!=nullptr,"epoch commit ring missing");
            auto ringView=static_cast<const std::uint8_t*>(MapViewOfFile(ringMapping,FILE_MAP_READ,0,0,48));
            Check(ringView!=nullptr,"epoch commit ring view");
            const auto committed=*reinterpret_cast<const std::uint32_t*>(ringView+32);
            UnmapViewOfFile(ringView); CloseHandle(ringMapping);
            Check(committed==8,"ready published before three ring epochs");
        }
        UnmapViewOfFile(ready); CloseHandle(readyMapping);
        Check(SLBotsGoal_PublishObservation(op.data()) < 0, "old epoch accepted");
        UnmapViewOfFile(view); CloseHandle(mapping); SLBotsGoal_Close();
        std::cout << "goal golden, CRC, malformed records and V2 handshake/mapping passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

