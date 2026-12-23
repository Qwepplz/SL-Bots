// Generated layout/enum declarations from goal_contracts.py; V1 is unchanged.
#pragma once
#include "protocol.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace sl_bots::ipc {
inline constexpr char kGoalProtocolMagic[8] = {'S','L','B','O','T','S','2','\0'};
inline constexpr std::uint16_t kGoalSchemaVersion = 2;
inline constexpr std::uint32_t kGoalAbiVersion = 4;
inline constexpr std::uint16_t kGoalObservationPacketSize = 5156;
inline constexpr std::uint16_t kGoalActionPacketSize = 1316;
enum class TaskKindV4 : std::uint32_t {
    MOVE = 0,
    HOLD = 1,
    FOLLOW = 2,
    UTILITY = 3,
    PLANT = 4,
    DEFUSE = 5,
};

enum class TaskCommandV4 : std::uint32_t {
    KEEP = 0,
    REPLACE = 1,
    CANCEL = 2,
};

enum class GoalKindV4 : std::uint32_t {
    ANCHOR = 0,
    TEAMMATE = 1,
    UTILITY = 2,
    BOMBSITE = 3,
    BOMB = 4,
};

enum class TaskStatusV4 : std::uint32_t {
    RUNNING = 0,
    ARRIVED = 1,
    BLOCKED = 2,
    COMPLETED = 3,
    FAILED = 4,
    CANCELLED = 5,
};

enum class UtilityStageV4 : std::uint32_t {
    APPROACH = 0,
    ALIGN = 1,
    READY = 2,
    EXECUTING = 3,
    RELEASED = 4,
    SETTLING = 5,
    COMPLETED = 6,
    FAILED = 7,
};

enum class OperationKindV4 : std::int32_t {
    NONE = -1,
    WEAPON = 0,
    BUY = 1,
    RELOAD = 2,
};

enum class ContextValidV4 : std::uint32_t {
    NAV = 1,
    MONEY = 2,
    INVENTORY = 4,
    BOMB = 8,
    EYE = 16,
    TASK = 32,
    PATH = 64,
    UTILITY = 128,
    MODEL_TICKS = 256,
    OPERATION = 512,
    VELOCITY = 1024,
};

enum class RequestFlagsV4 : std::uint32_t {
    SILENT = 1,
    HOLD_FIRE = 2,
    VISIBLE_ENEMY = 4,
    RELOAD = 8,
};

enum class RequestValidV4 : std::uint32_t {
    TASK = 1,
    GOAL = 2,
    MOVEMENT = 4,
    LOOK = 8,
    UTILITY = 16,
    WEAPON = 32,
    BUY = 64,
    OPERATION = 128,
    JUMP = 256,
};
#pragma pack(push, 1)
struct GoalObservationV2 {
    std::uint8_t payload[256];
    std::uint32_t userid;
    std::uint32_t life_id;
    std::uint32_t context_valid_mask;
    std::int32_t nav_area_id;
    std::int32_t money;
    std::uint32_t inventory_mask;
    std::uint32_t bomb_known_flags;
    float bomb_position[3];
    float eye_offset[3];
    std::uint32_t task_id;
    std::uint32_t task_status;
    std::uint32_t reason;
    float path_remaining;
    std::uint32_t blocked_ticks;
    std::int32_t utility_id;
    std::uint32_t utility_stage;
    std::int32_t decision_source_tick;
    std::int32_t movement_source_tick;
    std::uint32_t operation_id;
    std::uint32_t operation_result;
    float self_velocity_world[3];
    std::uint8_t reserved[148];
};

struct GoalExecutionRequestV2 {
    std::int32_t target_tick;
    std::int32_t source_tick;
    std::uint32_t userid;
    std::uint32_t life_id;
    std::uint32_t generation;
    std::uint32_t task_id;
    std::int32_t decision_source_tick;
    std::int32_t movement_source_tick;
    std::uint32_t task_kind;
    std::uint32_t goal_kind;
    std::int32_t goal_id;
    std::int32_t utility_id;
    float move_world_x;
    float move_world_y;
    std::uint32_t stance;
    std::uint32_t jump_request_id;
    std::int32_t jump_target_tick;
    float desired_yaw;
    float desired_pitch;
    std::int32_t weapon_select;
    std::int32_t buy_action;
    std::uint32_t flags;
    float goal_position[3];
    std::uint32_t operation_id;
    std::uint32_t route_id;
    std::uint32_t valid_mask;
    std::uint8_t reserved[16];
};
#pragma pack(pop)
static_assert(sizeof(GoalObservationV2) == 512);
static_assert(offsetof(GoalObservationV2, payload) == 0);
static_assert(offsetof(GoalObservationV2, userid) == 256);
static_assert(offsetof(GoalObservationV2, life_id) == 260);
static_assert(offsetof(GoalObservationV2, context_valid_mask) == 264);
static_assert(offsetof(GoalObservationV2, nav_area_id) == 268);
static_assert(offsetof(GoalObservationV2, money) == 272);
static_assert(offsetof(GoalObservationV2, inventory_mask) == 276);
static_assert(offsetof(GoalObservationV2, bomb_known_flags) == 280);
static_assert(offsetof(GoalObservationV2, bomb_position) == 284);
static_assert(offsetof(GoalObservationV2, eye_offset) == 296);
static_assert(offsetof(GoalObservationV2, task_id) == 308);
static_assert(offsetof(GoalObservationV2, task_status) == 312);
static_assert(offsetof(GoalObservationV2, reason) == 316);
static_assert(offsetof(GoalObservationV2, path_remaining) == 320);
static_assert(offsetof(GoalObservationV2, blocked_ticks) == 324);
static_assert(offsetof(GoalObservationV2, utility_id) == 328);
static_assert(offsetof(GoalObservationV2, utility_stage) == 332);
static_assert(offsetof(GoalObservationV2, decision_source_tick) == 336);
static_assert(offsetof(GoalObservationV2, movement_source_tick) == 340);
static_assert(offsetof(GoalObservationV2, operation_id) == 344);
static_assert(offsetof(GoalObservationV2, operation_result) == 348);
static_assert(offsetof(GoalObservationV2, self_velocity_world) == 352);
static_assert(sizeof(GoalExecutionRequestV2) == 128);
static_assert(offsetof(GoalExecutionRequestV2, target_tick) == 0);
static_assert(offsetof(GoalExecutionRequestV2, source_tick) == 4);
static_assert(offsetof(GoalExecutionRequestV2, userid) == 8);
static_assert(offsetof(GoalExecutionRequestV2, life_id) == 12);
static_assert(offsetof(GoalExecutionRequestV2, generation) == 16);
static_assert(offsetof(GoalExecutionRequestV2, task_id) == 20);
static_assert(offsetof(GoalExecutionRequestV2, decision_source_tick) == 24);
static_assert(offsetof(GoalExecutionRequestV2, movement_source_tick) == 28);
static_assert(offsetof(GoalExecutionRequestV2, task_kind) == 32);
static_assert(offsetof(GoalExecutionRequestV2, goal_kind) == 36);
static_assert(offsetof(GoalExecutionRequestV2, goal_id) == 40);
static_assert(offsetof(GoalExecutionRequestV2, utility_id) == 44);
static_assert(offsetof(GoalExecutionRequestV2, move_world_x) == 48);
static_assert(offsetof(GoalExecutionRequestV2, move_world_y) == 52);
static_assert(offsetof(GoalExecutionRequestV2, stance) == 56);
static_assert(offsetof(GoalExecutionRequestV2, jump_request_id) == 60);
static_assert(offsetof(GoalExecutionRequestV2, jump_target_tick) == 64);
static_assert(offsetof(GoalExecutionRequestV2, desired_yaw) == 68);
static_assert(offsetof(GoalExecutionRequestV2, desired_pitch) == 72);
static_assert(offsetof(GoalExecutionRequestV2, weapon_select) == 76);
static_assert(offsetof(GoalExecutionRequestV2, buy_action) == 80);
static_assert(offsetof(GoalExecutionRequestV2, flags) == 84);
static_assert(offsetof(GoalExecutionRequestV2, goal_position) == 88);
static_assert(offsetof(GoalExecutionRequestV2, operation_id) == 100);
static_assert(offsetof(GoalExecutionRequestV2, route_id) == 104);
static_assert(offsetof(GoalExecutionRequestV2, valid_mask) == 108);

inline bool GoalZero(const std::uint8_t* data, std::size_t n) {
    return std::all_of(data, data+n, [](std::uint8_t v) { return v == 0; });
}

inline bool IsGoalObservationValid(const GoalObservationV2& o) {
    if (!o.userid || !o.life_id || (o.context_valid_mask & ~2047u) ||
        o.task_status > 5 || o.utility_stage > 7 || o.money < 0 ||
        o.path_remaining < 0 || (o.bomb_known_flags & ~15u) ||
        !GoalZero(o.reserved, sizeof(o.reserved))) return false;
    for (const float v : o.bomb_position) if (!std::isfinite(v)) return false;
    for (const float v : o.eye_offset) if (!std::isfinite(v)) return false;
    if (!std::isfinite(o.path_remaining)) return false;
    for (const float v : o.self_velocity_world) if (!std::isfinite(v)) return false;
    constexpr std::size_t bounds[][2] = {{268,272},{272,276},{276,280},{280,296},
        {296,308},{308,320},{320,328},{328,336},{336,344},{344,352},{352,364}};
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&o);
    for (std::size_t bit=0; bit<11; ++bit)
        if (!(o.context_valid_mask & (1u << bit)) &&
            !GoalZero(bytes+bounds[bit][0], bounds[bit][1]-bounds[bit][0])) return false;
    return true;
}

inline bool IsGoalRequestValid(const GoalExecutionRequestV2& r) {
    if (!r.userid || !r.life_id || r.task_kind > 5 || r.goal_kind > 4 || r.stance > 2 ||
        (r.flags & ~15u) || (r.valid_mask & ~511u) || (r.flags & 6u) == 6u ||
        r.source_tick < 0 ||
        static_cast<std::int64_t>(r.target_tick) != static_cast<std::int64_t>(r.source_tick)+1 ||
        r.decision_source_tick < 0 || r.decision_source_tick > r.source_tick ||
        r.movement_source_tick < 0 || r.movement_source_tick > r.source_tick ||
        !GoalZero(r.reserved, sizeof(r.reserved))) return false;
    if (!std::isfinite(r.move_world_x)) return false;
    if (!std::isfinite(r.move_world_y)) return false;
    if (!std::isfinite(r.desired_yaw)) return false;
    if (!std::isfinite(r.desired_pitch)) return false;
    for (const float v : r.goal_position) if (!std::isfinite(v)) return false;
    return std::hypot(static_cast<double>(r.move_world_x), static_cast<double>(r.move_world_y)) <= 450.0001 &&
        r.desired_yaw >= -180 && r.desired_yaw <= 180 &&
        r.desired_pitch >= -89 && r.desired_pitch <= 89 &&
        (!r.jump_request_id || r.jump_target_tick == r.target_tick);
}

inline std::uint32_t GoalCrc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc=0xffffffffu;
    for (std::size_t i=0; i<size; ++i) {
        crc ^= i >= 32 && i < 36 ? 0u : data[i];
        for (int bit=0; bit<8; ++bit)
            crc = (crc >> 1u) ^ (0xedb88320u & (0u-(crc & 1u)));
    }
    return crc ^ 0xffffffffu;
}

inline bool IsGoalPacketValid(const std::uint8_t* data, std::size_t size, std::uint16_t row) {
    if (!data || (row != 512 && row != 128) || size != 36u+10u*row) return false;
    ProtocolHeaderV1 h{};
    std::memcpy(&h, data, sizeof(h));
    if (std::memcmp(h.magic,kGoalProtocolMagic,8) || h.schema_version != 2 ||
        h.record_size != size || h.bot_count > 10 || h.reserved || h.crc32 != GoalCrc32(data,size)) return false;
    for (std::size_t i=0; i<h.bot_count; ++i) {
        if (row == 512) {
            GoalObservationV2 o{}; std::memcpy(&o,data+36+i*row,512);
            if (!IsGoalObservationValid(o)) return false;
        } else {
            GoalExecutionRequestV2 r{}; std::memcpy(&r,data+36+i*row,128);
            if (!IsGoalRequestValid(r) || static_cast<std::uint32_t>(r.source_tick) != h.server_tick) return false;
        }
    }
    const auto used = 36u+static_cast<std::size_t>(h.bot_count)*row;
    return GoalZero(data+used,size-used);
}
} // namespace sl_bots::ipc

