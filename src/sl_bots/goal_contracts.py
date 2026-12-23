"""Versioned goal-control wire contracts; V1 payloads retain their original meaning."""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum, IntFlag
import math
import struct
import zlib
from .contracts import ProtocolError, HEADER_STRUCT, HEADER_SIZE, MAX_BOTS

GOAL_MAGIC = b"SLBOTS2\0"
GOAL_SCHEMA_VERSION = 2
GOAL_ABI_VERSION = 4
GOAL_OBSERVATION_BYTES = 512
GOAL_REQUEST_BYTES = 128
NONE = -1

class StageFlagsV4(IntFlag):
    MATCH_LIVE = 1 << 0
    FROZEN = 1 << 1


class TaskKindV4(IntEnum):
    MOVE = 0
    HOLD = 1
    FOLLOW = 2
    UTILITY = 3
    PLANT = 4
    DEFUSE = 5

class TaskCommandV4(IntEnum):
    KEEP = 0
    REPLACE = 1
    CANCEL = 2

class GoalKindV4(IntEnum):
    ANCHOR = 0
    TEAMMATE = 1
    UTILITY = 2
    BOMBSITE = 3
    BOMB = 4

class TaskStatusV4(IntEnum):
    RUNNING = 0
    ARRIVED = 1
    BLOCKED = 2
    COMPLETED = 3
    FAILED = 4
    CANCELLED = 5

class UtilityStageV4(IntEnum):
    APPROACH = 0
    ALIGN = 1
    READY = 2
    EXECUTING = 3
    RELEASED = 4
    SETTLING = 5
    COMPLETED = 6
    FAILED = 7

class OperationKindV4(IntEnum):
    NONE = -1
    WEAPON = 0
    BUY = 1
    RELOAD = 2

class ContextValidV4(IntFlag):
    NAV = 1
    MONEY = 2
    INVENTORY = 4
    BOMB = 8
    EYE = 16
    TASK = 32
    PATH = 64
    UTILITY = 128
    MODEL_TICKS = 256
    OPERATION = 512
    VELOCITY = 1024

class RequestFlagsV4(IntFlag):
    SILENT = 1
    HOLD_FIRE = 2
    VISIBLE_ENEMY = 4
    RELOAD = 8

class RequestValidV4(IntFlag):
    TASK = 1
    GOAL = 2
    MOVEMENT = 4
    LOOK = 8
    UTILITY = 16
    WEAPON = 32
    BUY = 64
    OPERATION = 128
    JUMP = 256

# Canonical offset tables used to generate the C++/SourcePawn declarations.
GOAL_OBSERVATION_LAYOUT = (
    ("payload", 0, "256s"),
    ("userid", 256, "I"),
    ("life_id", 260, "I"),
    ("context_valid_mask", 264, "I"),
    ("nav_area_id", 268, "i"),
    ("money", 272, "i"),
    ("inventory_mask", 276, "I"),
    ("bomb_known_flags", 280, "I"),
    ("bomb_position", 284, "3f"),
    ("eye_offset", 296, "3f"),
    ("task_id", 308, "I"),
    ("task_status", 312, "I"),
    ("reason", 316, "I"),
    ("path_remaining", 320, "f"),
    ("blocked_ticks", 324, "I"),
    ("utility_id", 328, "i"),
    ("utility_stage", 332, "I"),
    ("decision_source_tick", 336, "i"),
    ("movement_source_tick", 340, "i"),
    ("operation_id", 344, "I"),
    ("operation_result", 348, "I"),
    ("self_velocity_world", 352, "3f"),
)
GOAL_REQUEST_LAYOUT = (
    ("target_tick", 0, "i"),
    ("source_tick", 4, "i"),
    ("userid", 8, "I"),
    ("life_id", 12, "I"),
    ("generation", 16, "I"),
    ("task_id", 20, "I"),
    ("decision_source_tick", 24, "i"),
    ("movement_source_tick", 28, "i"),
    ("task_kind", 32, "I"),
    ("goal_kind", 36, "I"),
    ("goal_id", 40, "i"),
    ("utility_id", 44, "i"),
    ("move_world_x", 48, "f"),
    ("move_world_y", 52, "f"),
    ("stance", 56, "I"),
    ("jump_request_id", 60, "I"),
    ("jump_target_tick", 64, "i"),
    ("desired_yaw", 68, "f"),
    ("desired_pitch", 72, "f"),
    ("weapon_select", 76, "i"),
    ("buy_action", 80, "i"),
    ("flags", 84, "I"),
    ("goal_position", 88, "3f"),
    ("operation_id", 100, "I"),
    ("route_id", 104, "I"),
    ("valid_mask", 108, "I"),
)
CONTEXT_GROUPS = ((268,272),(272,276),(276,280),(280,296),(296,308),
                  (308,320),(320,328),(328,336),(336,344),(344,352),(352,364))

@dataclass(frozen=True, slots=True)
class IdentityV4:
    epoch: int
    userid: int
    life_id: int

@dataclass(frozen=True, slots=True)
class DecisionIntentV4:
    command: TaskCommandV4 = TaskCommandV4.KEEP
    task: TaskKindV4 = TaskKindV4.HOLD
    goal_key: str | None = None
    via_anchor_key: str | None = None
    silent: bool = False
    engagement: str = "hold_fire"
    look_anchor_key: str | None = None
    weapon_select: int = NONE
    buy_action: int = NONE
    reload: bool = False
    operation_id: int = 0

@dataclass(frozen=True, slots=True)
class TaskFeedbackV4:
    task_id: int
    status: TaskStatusV4 = TaskStatusV4.RUNNING
    reason: str = ""
    path_remaining: float = 0.0
    blocked_duration: float = 0.0
    actual_utility_stage: UtilityStageV4 = UtilityStageV4.APPROACH
    last_operation_result: int = 0

@dataclass(frozen=True, slots=True)
class GoalObservationV2:
    payload: bytes = bytes(256)
    userid: int = 1
    life_id: int = 1
    context_valid_mask: int = 0
    nav_area_id: int = 0
    money: int = 0
    inventory_mask: int = 0
    bomb_known_flags: int = 0
    bomb_position: tuple[float,float,float] = (0.0,0.0,0.0)
    eye_offset: tuple[float,float,float] = (0.0,0.0,0.0)
    task_id: int = 0
    task_status: int = 0
    reason: int = 0
    path_remaining: float = 0.0
    blocked_ticks: int = 0
    utility_id: int = 0
    utility_stage: int = 0
    decision_source_tick: int = 0
    movement_source_tick: int = 0
    operation_id: int = 0
    operation_result: int = 0
    self_velocity_world: tuple[float,float,float] = (0.0,0.0,0.0)

@dataclass(frozen=True, slots=True)
class GoalExecutionRequestV2:
    target_tick: int
    source_tick: int
    userid: int
    life_id: int
    generation: int
    task_id: int = 0
    decision_source_tick: int = 0
    movement_source_tick: int = 0
    task_kind: int = TaskKindV4.HOLD
    goal_kind: int = GoalKindV4.ANCHOR
    goal_id: int = NONE
    utility_id: int = NONE
    move_world_x: float = 0.0
    move_world_y: float = 0.0
    stance: int = 0
    jump_request_id: int = 0
    jump_target_tick: int = -1
    desired_yaw: float = 0.0
    desired_pitch: float = 0.0
    weapon_select: int = NONE
    buy_action: int = NONE
    flags: int = RequestFlagsV4.HOLD_FIRE
    goal_position: tuple[float,float,float] = (0.0,0.0,0.0)
    operation_id: int = 0
    route_id: int = 0
    valid_mask: int = 0

@dataclass(frozen=True, slots=True)
class GoalBatchV2:
    epoch: int
    server_tick: int
    write_sequence: int
    records: tuple[GoalObservationV2 | GoalExecutionRequestV2, ...]
    record_type: str

def _integer(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ProtocolError(f"invalid {name}")
    return value

def _enum(value, enum):
    _integer(value, 0, max(int(v) for v in enum), enum.__name__)

def _pack_fields(value, layout, size):
    result = bytearray(size)
    try:
        for name, offset, fmt in layout:
            field = getattr(value, name)
            if fmt.endswith("s"):
                if not isinstance(field, bytes) or len(field) != 256:
                    raise ProtocolError("OBS1 payload must be 256 bytes")
                values = (field,)
            elif fmt.endswith("f"):
                values = (field,) if fmt == "f" else tuple(field)
                if len(values) != (1 if fmt == "f" else 3) or not all(math.isfinite(v) for v in values):
                    raise ProtocolError(f"nonfinite or invalid {name}")
            else:
                _integer(field, 0 if fmt == "I" else -(2**31), 2**32-1 if fmt == "I" else 2**31-1, name)
                values = (field,)
            struct.pack_into("<" + fmt, result, offset, *values)
    except (ValueError, OverflowError, TypeError, struct.error) as exc:
        raise ProtocolError(str(exc)) from exc
    return bytes(result)

def _decode_fields(data, layout, size, reserved_start, cls):
    data = bytes(data)
    if len(data) != size or any(data[reserved_start:]):
        raise ProtocolError("record size or reserved bytes invalid")
    fields = {}
    for name, offset, fmt in layout:
        values = struct.unpack_from("<" + fmt, data, offset)
        fields[name] = values if fmt == "3f" else values[0]
    return cls(**fields)

def encode_goal_observation(o: GoalObservationV2) -> bytes:
    data = _pack_fields(o, GOAL_OBSERVATION_LAYOUT, 512)
    if not o.userid or not o.life_id or o.context_valid_mask & ~2047:
        raise ProtocolError("observation identity or mask invalid")
    _enum(o.task_status, TaskStatusV4)
    _enum(o.utility_stage, UtilityStageV4)
    if o.money < 0 or o.path_remaining < 0 or o.bomb_known_flags & ~15:
        raise ProtocolError("invalid observation context")
    for bit, (start, end) in enumerate(CONTEXT_GROUPS):
        if not o.context_valid_mask & (1 << bit) and any(data[start:end]):
            raise ProtocolError("unknown context fields must be zero")
    return data

def decode_goal_observation(data: bytes) -> GoalObservationV2:
    o = _decode_fields(data, GOAL_OBSERVATION_LAYOUT, 512, 364, GoalObservationV2)
    encode_goal_observation(o)
    return o

def encode_goal_request(r: GoalExecutionRequestV2) -> bytes:
    data = _pack_fields(r, GOAL_REQUEST_LAYOUT, 128)
    _enum(r.task_kind, TaskKindV4)
    _enum(r.goal_kind, GoalKindV4)
    _integer(r.stance, 0, 2, "stance")
    if not r.userid or not r.life_id or r.flags & ~15 or r.valid_mask & ~511:
        raise ProtocolError("request identity, flags or mask invalid")
    if r.flags & 6 == 6:
        raise ProtocolError("engagement modes are mutually exclusive")
    if r.source_tick < 0 or r.target_tick != r.source_tick + 1:
        raise ProtocolError("request must target exactly source Tick+1")
    if not 0 <= r.decision_source_tick <= r.source_tick or not 0 <= r.movement_source_tick <= r.source_tick:
        raise ProtocolError("model source tick invalid")
    if math.hypot(r.move_world_x, r.move_world_y) > 450.0001:
        raise ProtocolError("movement magnitude exceeds UserCmd limit")
    if not -180 <= r.desired_yaw <= 180 or not -89 <= r.desired_pitch <= 89:
        raise ProtocolError("desired angles invalid")
    if r.jump_request_id and r.jump_target_tick != r.target_tick:
        raise ProtocolError("jump pulse must target current command")
    return data

def decode_goal_request(data: bytes) -> GoalExecutionRequestV2:
    r = _decode_fields(data, GOAL_REQUEST_LAYOUT, 128, 112, GoalExecutionRequestV2)
    encode_goal_request(r)
    return r

def validate_request(r, identity: IdentityV4, command_tick: int, generation: int, *, packet_epoch=None):
    encode_goal_request(r)
    if (r.userid, r.life_id, r.target_tick, r.generation) != (identity.userid, identity.life_id, command_tick, generation):
        raise ProtocolError("stale tick, identity or generation")
    if packet_epoch is not None and packet_epoch != identity.epoch:
        raise ProtocolError("stale epoch")
    if r.valid_mask & RequestValidV4.TASK and r.source_tick - r.decision_source_tick > 128:
        raise ProtocolError("decision confirmation expired")
    if r.valid_mask & RequestValidV4.MOVEMENT and r.source_tick - r.movement_source_tick >= 48:
        raise ProtocolError("movement plan expired")

def encode_goal_batch(records, *, epoch, server_tick, write_sequence, record_type=None):
    records = tuple(records)
    if record_type is None:
        record_type = "observation" if records and isinstance(records[0], GoalObservationV2) else "request"
    if record_type not in ("request", "observation") or len(records) > MAX_BOTS:
        raise ProtocolError("invalid record type or Bot count")
    expected = GoalObservationV2 if record_type == "observation" else GoalExecutionRequestV2
    if any(not isinstance(r, expected) for r in records):
        raise ProtocolError("mixed record versions or kinds")
    for name, value, bits in (("epoch",epoch,32),("server_tick",server_tick,32),("write_sequence",write_sequence,64)):
        _integer(value, 0, 2**bits-1, name)
    if record_type == "request" and any(r.source_tick != server_tick for r in records):
        raise ProtocolError("packet source tick differs from request")
    encode = encode_goal_observation if record_type == "observation" else encode_goal_request
    size = 512 if record_type == "observation" else 128
    payload = b"".join(encode(r) for r in records) + bytes((MAX_BOTS-len(records))*size)
    header = HEADER_STRUCT.pack(GOAL_MAGIC, 2, HEADER_SIZE+MAX_BOTS*size, epoch, server_tick, len(records), 0, write_sequence, 0)
    crc = zlib.crc32(header + payload) & 0xffffffff
    return header[:32] + struct.pack("<I", crc) + payload

def decode_goal_batch(data, *, record_type):
    data = bytes(data)
    if record_type not in ("request", "observation") or len(data) < HEADER_SIZE:
        raise ProtocolError("invalid packet kind or size")
    magic, version, size, epoch, tick, count, reserved, seq, crc = HEADER_STRUCT.unpack_from(data)
    row = 512 if record_type == "observation" else 128
    if (magic, version, size, reserved) != (GOAL_MAGIC,2,HEADER_SIZE+MAX_BOTS*row,0) or len(data) != size or count > MAX_BOTS:
        raise ProtocolError("V2 header mismatch")
    if zlib.crc32(data[:32]+bytes(4)+data[36:]) & 0xffffffff != crc:
        raise ProtocolError("CRC32 mismatch")
    if any(data[36+count*row:]):
        raise ProtocolError("unused Bot slots must be zero")
    decode = decode_goal_observation if record_type == "observation" else decode_goal_request
    records = tuple(decode(data[36+i*row:36+(i+1)*row]) for i in range(count))
    if record_type == "request" and any(r.source_tick != tick for r in records):
        raise ProtocolError("request source tick differs from header")
    return GoalBatchV2(epoch, tick, seq, records, record_type)


@dataclass(frozen=True)
class GoalConfigV4:
    purpose: str
    data_root: "Path"
    server_hz: int
    decision_hz: int
    movement_hz: int
    hard_min_ticks: int
    raw: dict

    @property
    def decision_interval_ticks(self) -> int:
        return self.server_hz // self.decision_hz

    @property
    def movement_interval_ticks(self) -> int:
        return self.server_hz // self.movement_hz


def load_goal_config(path: "Path") -> GoalConfigV4:
    from pathlib import Path
    import yaml
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != "goal-control-v4":
        raise ValueError("goal-control-v4 schema is required")
    if raw.get("purpose") != "test_only" or raw.get("map", "de_mirage") != "de_mirage":
        raise ValueError("only test_only de_mirage is authorized")
    runtime = raw.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime must be a mapping")
    values = {key: runtime.get(key, default) for key, default in
              (("server_hz", 128), ("decision_hz", 4), ("movement_hz", 16), ("hard_min_ticks", 2))}
    for key, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    server = values["server_hz"]; minimum = values["hard_min_ticks"]
    if server != 128 or minimum < 2 or minimum > 128:
        raise ValueError("128Hz server and hard_min_ticks >=2 are required")
    for key in ("decision_hz", "movement_hz"):
        hz = values[key]
        if hz > 64 or server % hz or server // hz < minimum:
            raise ValueError(f"{key} must divide 128 with dispatch spacing >= hard_min_ticks")
    if raw.get("training", {}).get("seeds", [7, 17, 29]) != [7, 17, 29]:
        raise ValueError("the frozen seeds are 7/17/29")
    root = Path(raw["data_root"])
    if not root.is_absolute():
        raise ValueError("an absolute external data_root is required")
    project = Path(__file__).resolve().parents[2]
    if root.resolve().is_relative_to(project):
        raise ValueError("data_root must be outside the repository")
    return GoalConfigV4(raw["purpose"], root, **values, raw=raw)

