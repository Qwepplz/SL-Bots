// Generated declarations from goal_contracts.py.
#if defined _sl_bots_goal_control_included
    #endinput
#endif
#define _sl_bots_goal_control_included
#include <sl_bots_ipc>

#define SLBOTS_GOAL_ABI_VERSION 4
#define SLBOTS_GOAL_SCHEMA_VERSION 2
#define SLBOTS_GOAL_MAGIC "SLBOTS2"
#define SLBOTS_GOAL_OBSERVATION_BYTES 512
#define SLBOTS_GOAL_REQUEST_BYTES 128
#define SLBOTS_GOAL_OBSERVATION_PACKET_BYTES 5156
#define SLBOTS_GOAL_OBSERVATION_PACKET_WORDS 1289
#define SLBOTS_GOAL_ACTION_PACKET_BYTES 1316
#define SLBOTS_GOAL_ACTION_PACKET_WORDS 329
#define SLBOTS_GOAL_ALL_CAPABILITIES 31
enum {
    SLBOTS_GOAL_TASK_KIND_MOVE = 0,
    SLBOTS_GOAL_TASK_KIND_HOLD = 1,
    SLBOTS_GOAL_TASK_KIND_FOLLOW = 2,
    SLBOTS_GOAL_TASK_KIND_UTILITY = 3,
    SLBOTS_GOAL_TASK_KIND_PLANT = 4,
    SLBOTS_GOAL_TASK_KIND_DEFUSE = 5,
};

enum {
    SLBOTS_GOAL_TASK_COMMAND_KEEP = 0,
    SLBOTS_GOAL_TASK_COMMAND_REPLACE = 1,
    SLBOTS_GOAL_TASK_COMMAND_CANCEL = 2,
};

enum {
    SLBOTS_GOAL_GOAL_KIND_ANCHOR = 0,
    SLBOTS_GOAL_GOAL_KIND_TEAMMATE = 1,
    SLBOTS_GOAL_GOAL_KIND_UTILITY = 2,
    SLBOTS_GOAL_GOAL_KIND_BOMBSITE = 3,
    SLBOTS_GOAL_GOAL_KIND_BOMB = 4,
};

enum {
    SLBOTS_GOAL_TASK_STATUS_RUNNING = 0,
    SLBOTS_GOAL_TASK_STATUS_ARRIVED = 1,
    SLBOTS_GOAL_TASK_STATUS_BLOCKED = 2,
    SLBOTS_GOAL_TASK_STATUS_COMPLETED = 3,
    SLBOTS_GOAL_TASK_STATUS_FAILED = 4,
    SLBOTS_GOAL_TASK_STATUS_CANCELLED = 5,
};

enum {
    SLBOTS_GOAL_UTILITY_STAGE_APPROACH = 0,
    SLBOTS_GOAL_UTILITY_STAGE_ALIGN = 1,
    SLBOTS_GOAL_UTILITY_STAGE_READY = 2,
    SLBOTS_GOAL_UTILITY_STAGE_EXECUTING = 3,
    SLBOTS_GOAL_UTILITY_STAGE_RELEASED = 4,
    SLBOTS_GOAL_UTILITY_STAGE_SETTLING = 5,
    SLBOTS_GOAL_UTILITY_STAGE_COMPLETED = 6,
    SLBOTS_GOAL_UTILITY_STAGE_FAILED = 7,
};

enum {
    SLBOTS_GOAL_OPERATION_KIND_NONE = -1,
    SLBOTS_GOAL_OPERATION_KIND_WEAPON = 0,
    SLBOTS_GOAL_OPERATION_KIND_BUY = 1,
    SLBOTS_GOAL_OPERATION_KIND_RELOAD = 2,
};

enum {
    SLBOTS_GOAL_CONTEXT_VALID_NAV = 1,
    SLBOTS_GOAL_CONTEXT_VALID_MONEY = 2,
    SLBOTS_GOAL_CONTEXT_VALID_INVENTORY = 4,
    SLBOTS_GOAL_CONTEXT_VALID_BOMB = 8,
    SLBOTS_GOAL_CONTEXT_VALID_EYE = 16,
    SLBOTS_GOAL_CONTEXT_VALID_TASK = 32,
    SLBOTS_GOAL_CONTEXT_VALID_PATH = 64,
    SLBOTS_GOAL_CONTEXT_VALID_UTILITY = 128,
    SLBOTS_GOAL_CONTEXT_VALID_MODEL_TICKS = 256,
    SLBOTS_GOAL_CONTEXT_VALID_OPERATION = 512,
    SLBOTS_GOAL_CONTEXT_VALID_VELOCITY = 1024,
};

enum {
    SLBOTS_GOAL_REQUEST_FLAGS_SILENT = 1,
    SLBOTS_GOAL_REQUEST_FLAGS_HOLD_FIRE = 2,
    SLBOTS_GOAL_REQUEST_FLAGS_VISIBLE_ENEMY = 4,
    SLBOTS_GOAL_REQUEST_FLAGS_RELOAD = 8,
};

enum {
    SLBOTS_GOAL_REQUEST_VALID_TASK = 1,
    SLBOTS_GOAL_REQUEST_VALID_GOAL = 2,
    SLBOTS_GOAL_REQUEST_VALID_MOVEMENT = 4,
    SLBOTS_GOAL_REQUEST_VALID_LOOK = 8,
    SLBOTS_GOAL_REQUEST_VALID_UTILITY = 16,
    SLBOTS_GOAL_REQUEST_VALID_WEAPON = 32,
    SLBOTS_GOAL_REQUEST_VALID_BUY = 64,
    SLBOTS_GOAL_REQUEST_VALID_OPERATION = 128,
    SLBOTS_GOAL_REQUEST_VALID_JUMP = 256,
};

#define SLBOTS_GOAL_OBS_PAYLOAD 0
#define SLBOTS_GOAL_OBS_USERID 256
#define SLBOTS_GOAL_OBS_LIFE_ID 260
#define SLBOTS_GOAL_OBS_CONTEXT_VALID_MASK 264
#define SLBOTS_GOAL_OBS_NAV_AREA_ID 268
#define SLBOTS_GOAL_OBS_MONEY 272
#define SLBOTS_GOAL_OBS_INVENTORY_MASK 276
#define SLBOTS_GOAL_OBS_BOMB_KNOWN_FLAGS 280
#define SLBOTS_GOAL_OBS_BOMB_POSITION 284
#define SLBOTS_GOAL_OBS_EYE_OFFSET 296
#define SLBOTS_GOAL_OBS_TASK_ID 308
#define SLBOTS_GOAL_OBS_TASK_STATUS 312
#define SLBOTS_GOAL_OBS_REASON 316
#define SLBOTS_GOAL_OBS_PATH_REMAINING 320
#define SLBOTS_GOAL_OBS_BLOCKED_TICKS 324
#define SLBOTS_GOAL_OBS_UTILITY_ID 328
#define SLBOTS_GOAL_OBS_UTILITY_STAGE 332
#define SLBOTS_GOAL_OBS_DECISION_SOURCE_TICK 336
#define SLBOTS_GOAL_OBS_MOVEMENT_SOURCE_TICK 340
#define SLBOTS_GOAL_OBS_OPERATION_ID 344
#define SLBOTS_GOAL_OBS_OPERATION_RESULT 348
#define SLBOTS_GOAL_OBS_SELF_VELOCITY_WORLD 352
#define SLBOTS_GOAL_REQ_TARGET_TICK 0
#define SLBOTS_GOAL_REQ_SOURCE_TICK 4
#define SLBOTS_GOAL_REQ_USERID 8
#define SLBOTS_GOAL_REQ_LIFE_ID 12
#define SLBOTS_GOAL_REQ_GENERATION 16
#define SLBOTS_GOAL_REQ_TASK_ID 20
#define SLBOTS_GOAL_REQ_DECISION_SOURCE_TICK 24
#define SLBOTS_GOAL_REQ_MOVEMENT_SOURCE_TICK 28
#define SLBOTS_GOAL_REQ_TASK_KIND 32
#define SLBOTS_GOAL_REQ_GOAL_KIND 36
#define SLBOTS_GOAL_REQ_GOAL_ID 40
#define SLBOTS_GOAL_REQ_UTILITY_ID 44
#define SLBOTS_GOAL_REQ_MOVE_WORLD_X 48
#define SLBOTS_GOAL_REQ_MOVE_WORLD_Y 52
#define SLBOTS_GOAL_REQ_STANCE 56
#define SLBOTS_GOAL_REQ_JUMP_REQUEST_ID 60
#define SLBOTS_GOAL_REQ_JUMP_TARGET_TICK 64
#define SLBOTS_GOAL_REQ_DESIRED_YAW 68
#define SLBOTS_GOAL_REQ_DESIRED_PITCH 72
#define SLBOTS_GOAL_REQ_WEAPON_SELECT 76
#define SLBOTS_GOAL_REQ_BUY_ACTION 80
#define SLBOTS_GOAL_REQ_FLAGS 84
#define SLBOTS_GOAL_REQ_GOAL_POSITION 88
#define SLBOTS_GOAL_REQ_OPERATION_ID 100
#define SLBOTS_GOAL_REQ_ROUTE_ID 104
#define SLBOTS_GOAL_REQ_VALID_MASK 108

stock bool SLBotsGoal_Finite(float value) {
    return (view_as<int>(value) & 0x7f800000) != 0x7f800000;
}

stock int SLBotsGoal_Byte(const int[] data, int offset) {
    return (data[offset / 4] >>> ((offset % 4) * 8)) & 255;
}

stock int SLBotsGoal_Crc32(const int[] data, int bytes) {
    int crc = -1;
    for (int i=0; i<bytes; i++) {
        int value = (i >= 32 && i < 36) ? 0 : SLBotsGoal_Byte(data,i);
        crc ^= value;
        for (int bit=0; bit<8; bit++)
            crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
    }
    return ~crc;
}

stock bool SLBotsGoal_IsRequestValid(const int r[32]) {
    if (!r[2] || !r[3] || r[8] < 0 || r[8] > 5 || r[9] < 0 || r[9] > 4 ||
        r[14] < 0 || r[14] > 2 || (r[21] & ~15) || (r[27] & ~511) ||
        (r[21] & 6) == 6 || r[1] < 0 || r[1] >= 2147483647 || r[0] != r[1]+1 ||
        r[6] < 0 || r[6] > r[1] || r[7] < 0 || r[7] > r[1]) return false;
    int floats[] = {12,13,17,18,22,23,24};
    for (int i=0; i<sizeof(floats); i++)
        if (!SLBotsGoal_Finite(view_as<float>(r[floats[i]]))) return false;
    for (int i=28; i<32; i++) if (r[i]) return false;
    float x = view_as<float>(r[12]), y = view_as<float>(r[13]);
    return SquareRoot(x*x+y*y) <= 450.0001 &&
        view_as<float>(r[17]) >= -180.0 && view_as<float>(r[17]) <= 180.0 &&
        view_as<float>(r[18]) >= -89.0 && view_as<float>(r[18]) <= 89.0 &&
        (!r[15] || r[16] == r[0]);
}

stock bool SLBotsGoal_IsObservationValid(const int o[128]) {
    if (!o[64] || !o[65] || (o[66] & ~2047) || o[78] < 0 || o[78] > 5 ||
        o[83] < 0 || o[83] > 7 || o[68] < 0 || view_as<float>(o[80]) < 0.0 ||
        (o[70] & ~15)) return false;
    for (int i=91; i<128; i++) if (o[i]) return false;
    int floats[] = {71,72,73,74,75,76,80,88,89,90};
    for (int i=0; i<sizeof(floats); i++)
        if (!SLBotsGoal_Finite(view_as<float>(o[floats[i]]))) return false;
    int bounds[][2] = {{67,68},{68,69},{69,70},{70,74},{74,77},{77,80},
                      {80,82},{82,84},{84,86},{86,88},{88,91}};
    for (int bit=0; bit<11; bit++) {
        if (o[66] & (1 << bit)) continue;
        for (int word=bounds[bit][0]; word<bounds[bit][1]; word++)
            if (o[word]) return false;
    }
    return true;
}


// Full package/executor/hash readiness is checked by the bridge before this handshake.
native int SLBotsGoal_SetPackageHash(const char[] sha256,int generation);
native bool SLBotsGoal_PeerReady();
native bool SLBotsGoal_HashFile(const char[] path,char[] output,int maxLength);
native bool SLBotsGoal_ReadFrameTime(float &milliseconds, int &profileFrame);
native int SLBotsGoal_GetAbi();
native int SLBotsGoal_GetCapabilities();
native int SLBotsGoal_Open(const char[] name, int epoch, int capacity, int schema, int abi, int capabilities);
native int SLBotsGoal_PublishObservation(const int packet[SLBOTS_GOAL_OBSERVATION_PACKET_WORDS]);
native int SLBotsGoal_TryReadAction(int packet[SLBOTS_GOAL_ACTION_PACKET_WORDS]);
native int SLBotsGoal_PublishControl(const int packet[SLBOTS_CONTROL_EVENT_WORDS]);
native int SLBotsGoal_TryReadControl(int packet[SLBOTS_CONTROL_EVENT_WORDS]);
native int SLBotsGoal_GetHeartbeat();
native int SLBotsGoal_SwitchEpoch(int epoch);
native void SLBotsGoal_Abort();
native void SLBotsGoal_Close();
