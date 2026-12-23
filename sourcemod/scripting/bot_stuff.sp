#pragma semicolon 1

#include <sourcemod>
#include <sdkhooks>
#include <sdktools>
#include <cstrike>
#include <eItems>
#include <smlib>
#include <navmesh>
#include <dhooks>
#include <botmimic>
#include <PTaH>
#include <bot_steamids>
#include <eventptr>
#include <bot_reaction>

#undef REQUIRE_PLUGIN
#include <kento_rankme/rankme>
#define REQUIRE_PLUGIN

#define TEAMMATE_COLOR_COUNT 5
#define PROFILE_RANK_MIN 1
#define PROFILE_RANK_MAX 40
#define PROFILE_RANK_BASE_POINTS 1000
#define PROFILE_RANK_DEFAULT_MAX_POINTS 4400
#define BOMB_GUARD_CLEAR_RADIUS 500.0
#define RETAKE_SAVE_MONEY_THRESHOLD 3000
#define RETAKE_SAVE_MIN_BOMB_DISTANCE 1200.0
#define RETAKE_SAVE_MOVE_DISTANCE 900.0
#define RETAKE_SAVE_FAR_DISTANCE 2600.0
#define RETAKE_SAVE_TARGET_STEP 600.0
#define RETAKE_SAVE_START_DELAY 5.0
#define RETAKE_SAVE_PLANT_DISTANCE 400.0
#define RETAKE_SAVE_REPATH_INTERVAL 1.0
#define RETAKE_SAVE_MOVE_INTERVAL 0.5
#define RETAKE_SAVE_TARGET_REACHED_DISTANCE 96.0
#define RETAKE_SAVE_REACH_TIMEOUT 6.0
#define RETAKE_SAVE_PROGRESS_THRESHOLD 64.0
#define BOMB_MOVE_INTERVAL 0.5
#define BOMB_RETAKE_YIELD_MIN_TIME 12.0
#define CT_SAVE_COMMIT_MIN_BOMB_DISTANCE 1200.0
#define CT_SAVE_COMMIT_DEFUSE_CANCEL_DISTANCE 500.0

enum Get5State
{
	Get5State_None,
	Get5State_PreVeto,
	Get5State_Veto,
	Get5State_Warmup,
	Get5State_KnifeRound,
	Get5State_WaitingForKnifeRoundDecision,
	Get5State_GoingLive,
	Get5State_Live,
	Get5State_PendingRestore,
	Get5State_PostGame,
};

native Get5State Get5_GetGameState();

enum
{
	DEFIDX_DEAGLE = 1,
	DEFIDX_DUALIES = 2,
	DEFIDX_FIVESEVEN = 3,
	DEFIDX_GLOCK = 4,
	DEFIDX_AK47 = 7,
	DEFIDX_AUG = 8,
	DEFIDX_AWP = 9,
	DEFIDX_FAMAS = 10,
	DEFIDX_G3SG1 = 11,
	DEFIDX_GALIL = 13,
	DEFIDX_M249 = 14,
	DEFIDX_M4A4 = 16,
	DEFIDX_MAC10 = 17,
	DEFIDX_P90 = 19,
	DEFIDX_MP5SD = 23,
	DEFIDX_UMP45 = 24,
	DEFIDX_XM1014 = 25,
	DEFIDX_BIZON = 26,
	DEFIDX_MAG7 = 27,
	DEFIDX_NEGEV = 28,
	DEFIDX_SAWEDOFF = 29,
	DEFIDX_TEC9 = 30,
	DEFIDX_P2000 = 32,
	DEFIDX_MP7 = 33,
	DEFIDX_MP9 = 34,
	DEFIDX_NOVA = 35,
	DEFIDX_P250 = 36,
	DEFIDX_SCAR20 = 38,
	DEFIDX_SG556 = 39,
	DEFIDX_SSG08 = 40,
	DEFIDX_M4A1S = 60,
	DEFIDX_USPS = 61,
	DEFIDX_CZ75 = 63,
	DEFIDX_REVOLVER = 64,
	DEFIDX_FLASH = 43,
	DEFIDX_HE = 44,
	DEFIDX_SMOKE = 45,
	DEFIDX_MOLOTOV = 46,
	DEFIDX_DECOY = 47,
	DEFIDX_INCENDIARY = 48
};

BotReactionState g_sBotReaction[MAXPLAYERS+1];
int g_iReactionNextCycle, g_iReactionCycleId[MAXPLAYERS+1], g_iReactionCmdNum[MAXPLAYERS+1], g_iReactionPreButtons[MAXPLAYERS+1];
bool g_bReactionReadyLogged[MAXPLAYERS+1];
char g_szCrosshairCode[MAXPLAYERS+1][35], g_szPreviousBuy[MAXPLAYERS+1][128];
bool g_bIsBombScenario, g_bIsHostageScenario, g_bFreezetimeEnd, g_bBombPlanted, g_bHalftimeSwitch, g_bIsCompetitive;
int g_iLooseBombOffset, g_iEntityHandleOffset;
int g_iLooseBombDropperSerial;
int g_iLooseBombRescueSerial, g_iLooseBombRescueRef;
int g_iLooseBombSearchRef, g_iLooseBombSearchSerial;
int g_iLooseBombTriedSerial[MAXPLAYERS+1];
float g_fNextLooseBombRescueAt;
bool g_bForceT, g_bForceCT;
bool g_bUseCZ75[MAXPLAYERS+1], g_bUseUSP[MAXPLAYERS+1], g_bUseM4A1S[MAXPLAYERS+1], g_bDontSwitch[MAXPLAYERS+1];
bool g_bHasGottenDrop[MAXPLAYERS+1], g_bBuyingCheapDrop[MAXPLAYERS+1], g_bDropWaitForNeutral[MAXPLAYERS+1];

enum struct GroundWeaponCandidate
{
	int entRef;
	char classname[64];
}

enum struct WeaponPickupCandidate
{
	int entRef;
	float distanceSquared;
	int order;
}

ArrayList g_GroundWeaponCandidates;
int g_GroundWeaponCandidateTick = -1;

enum struct DropOrder
{
	int round;
	int donorSerial;
	int receiverSerial;
	int team;
	int primaryRef;
	CSWeaponID purchase;
	bool cheap;
}

enum struct DropClaim
{
	int round;
	int serial;
	int team;
	int weaponRef;
}

DropOrder g_DropOrder[MAXPLAYERS+1];
DropClaim g_DropDelivery[MAXPLAYERS+1], g_DropRecovery[MAXPLAYERS+1];
int g_iPurchasedDropRef[MAXPLAYERS+1];
const float DROP_RECOVERY_TIME = 8.0;
bool g_bIsProBot[MAXPLAYERS+1], g_bUncrouch[MAXPLAYERS+1], g_bSaveLocked[MAXPLAYERS+1], g_bIssuingSaveMove[MAXPLAYERS+1];
float g_fSaveConditionSince[MAXPLAYERS+1];
float g_fSaveTarget[MAXPLAYERS+1][3];
float g_fSaveNextRepathAt[MAXPLAYERS+1], g_fSaveNextMoveAt[MAXPLAYERS+1];
float g_fSaveLastProgressDist[MAXPLAYERS+1];
float g_fSaveLastProgressTime[MAXPLAYERS+1];
bool g_bSaveSettled[MAXPLAYERS+1];
float g_fBombMoveTarget[MAXPLAYERS+1][3], g_fNextBombMoveAt[MAXPLAYERS+1];
bool g_bSaveTargetValid[MAXPLAYERS+1], g_bBombMoveTargetValid[MAXPLAYERS+1];
float g_fSaveLookAtDebugTime[MAXPLAYERS+1];
bool g_bCTSaveLocked;
float g_fCTSaveConditionSince;
bool g_bSaveActiveCache[MAXPLAYERS+1];
bool g_bProfileRanksDirty;
int g_iProfileRank[MAXPLAYERS+1], g_iPlayerColor[MAXPLAYERS+1], g_iTarget[MAXPLAYERS+1], g_iPrevTarget[MAXPLAYERS+1], g_iActiveWeapon[MAXPLAYERS+1];
int g_iCurrentRound, g_iRoundsPlayed, g_iCTScore, g_iTScore;
int g_iProfileRankOffset, g_iPlayerColorOffset;
int g_iBotTargetSpotOffset, g_iBotNearbyEnemiesOffset, g_iFireWeaponOffset, g_iEnemyVisibleOffset, g_iBotProfileOffset, g_iBotSafeTimeOffset, g_iBotEnemyOffset, g_iBotLookAtSpotStateOffset, g_iBotMoraleOffset, g_iBotTaskOffset, g_iBotDispositionOffset;
float g_fBotOrigin[MAXPLAYERS+1][3], g_fTargetPos[MAXPLAYERS+1][3];
float g_fRoundStart, g_fFreezeTimeEnd;
float g_fLookAngleMaxAccel[MAXPLAYERS+1], g_fReactionTime[MAXPLAYERS+1], g_fAggression[MAXPLAYERS+1], g_fShootTimestamp[MAXPLAYERS+1], g_fCrouchTimestamp[MAXPLAYERS+1];
float g_fSniperRetreatCooldown[MAXPLAYERS+1];
float g_fBombPos[3];
int g_iPlantedBombRef, g_iMapBombRadiusOffset;
float g_fNextBombPlanAt, g_fBombBlastRadius;
bool g_bRetakeTooLate[MAXPLAYERS+1], g_bRetakeMustRun[MAXPLAYERS+1], g_bHoldDefuse[MAXPLAYERS+1];
enum struct RetakeYield
{
	int kitSerial;
	float minTimeLeft;
}

int g_RetakeYieldKitSerial[MAXPLAYERS+1];
RetakeYield g_RetakeLead;
float g_RetakeLeadSampleAt;

enum struct BombEscape
{
	float target[3];
	float travelDistance;
	float nextSearchAt;
	bool reachable;
	bool unreachable;
	bool active;
	bool foundCover;
	bool hasCover;
	bool safe;
	float cover[3];
}

BombEscape g_BombEscape[MAXPLAYERS+1];
float g_fBombsitePositions[16][3];
int g_iBombsiteCount;
StringMap g_smHumanTeammateColors;
ConVar g_cvGameMode;
ConVar g_cvGameType;
ConVar g_cvRecoilScale;
ConVar g_cvMaxRounds;
ConVar g_cvOTMaxRounds;
ConVar g_cvHalftime;
ConVar g_cvCanClinch;
ConVar g_cvFreezeTime;
ConVar g_cvRetakeSaveDebug;
ConVar g_cvForceSave;
ConVar g_cvAttackDebug;
ConVar g_cvReactionDebug;
Handle g_hBotMoveTo;
Handle g_hLookupBone;
Handle g_hGetBonePosition;
Handle g_hBotIsVisible;
Handle g_hBotIsHiding;
Handle g_hBotEquipBestWeapon;
Handle g_hBotSetLookAt;
Handle g_hSetCrosshairCode;
Handle g_hSwitchWeaponCall;
Handle g_hGetPlayerMaxSpeedCall;
Handle g_hReevaluateNativeTaskCall;
Handle g_hIsLineBlockedBySmoke;
Handle g_hAddMoney;
Handle g_hOnAudibleEvent;
Handle g_hTryToRetreat;
Handle g_hCheckPlayerTimer;
Handle g_hMoveToBombTimer;
Handle g_hPlayerResourceRetryTimer;
Handle g_hDropWeaponsTimer;
bool g_bPlayerResourceRetryLogged;
int g_iPlayerResourceRetryCount;
Address g_pTheBots;
CNavArea g_pCurrArea[MAXPLAYERS+1];
int g_iPlayerResourceEntity = -1;
int g_iAliveCountT, g_iAliveCountCT;
int g_iAvgMoneyT, g_iAvgMoneyCT;
float g_fLastNavUpdate[MAXPLAYERS+1][3];
float g_fWeaponPickupCooldown[MAXPLAYERS+1];
int g_iWeaponPickupRef[MAXPLAYERS+1], g_iWeaponPickupRule[MAXPLAYERS+1];
ArrayList g_WeaponPickupCandidates[MAXPLAYERS+1];
int g_iWeaponPickupCursor[MAXPLAYERS+1], g_iWeaponPickupScanRule[MAXPLAYERS+1];
float g_fRetakeSaveDebugTime[MAXPLAYERS+1];
float g_fAttackDebugTime[MAXPLAYERS+1];
static const char g_szTopBotNames[][] =
{
    "ZywOo", "donk", "ropz", "m0NESY", "sh1ro",
    "molodoy", "flameZ", "frozen", "KSCERATO", "Spinx"
};

static char g_szBoneNames[][] =  {
	"neck_0",
	"pelvis",
	"spine_0",
	"spine_1",
	"spine_2",
	"spine_3",
	"clavicle_l",
	"clavicle_r",
	"arm_upper_L",
	"arm_lower_L",
	"hand_L",
	"arm_upper_R",
	"arm_lower_R",
	"hand_R",
	"leg_upper_L",
	"leg_lower_L",
	"ankle_L",
	"leg_upper_R",
	"leg_lower_R",
	"ankle_R"
};

enum RouteType
{
	DEFAULT_ROUTE = 0,
	FASTEST_ROUTE,
	SAFEST_ROUTE,
	RETREAT_ROUTE
}

enum PriorityType
{
	PRIORITY_LOWEST = -1,
	PRIORITY_LOW,
	PRIORITY_MEDIUM,
	PRIORITY_HIGH,
	PRIORITY_UNINTERRUPTABLE
}

enum LookAtSpotState
{
	NOT_LOOKING_AT_SPOT,			///< not currently looking at a point in space
	LOOK_TOWARDS_SPOT,				///< in the process of aiming at m_lookAtSpot
	LOOK_AT_SPOT,					///< looking at m_lookAtSpot
	NUM_LOOK_AT_SPOT_STATES
}

enum TaskType
{
	SEEK_AND_DESTROY,
	PLANT_BOMB,
	FIND_TICKING_BOMB,
	DEFUSE_BOMB,
	GUARD_TICKING_BOMB,
	GUARD_BOMB_DEFUSER,
	GUARD_LOOSE_BOMB,
	GUARD_BOMB_ZONE,
	GUARD_INITIAL_ENCOUNTER,
	ESCAPE_FROM_BOMB,
	HOLD_POSITION,
	FOLLOW,
	VIP_ESCAPE,
	GUARD_VIP_ESCAPE_ZONE,
	COLLECT_HOSTAGES,
	RESCUE_HOSTAGES,
	GUARD_HOSTAGES,
	GUARD_HOSTAGE_RESCUE_ZONE,
	MOVE_TO_LAST_KNOWN_ENEMY_POSITION,
	MOVE_TO_SNIPER_SPOT,
	SNIPING,
	ESCAPE_FROM_FLAMES,
	NUM_TASKS
}

enum DispositionType
{
	ENGAGE_AND_INVESTIGATE,								///< engage enemies on sight and investigate enemy noises
	OPPORTUNITY_FIRE,									///< engage enemies on sight, but only look towards enemy noises, dont investigate
	SELF_DEFENSE,										///< only engage if fired on, or very close to enemy
	IGNORE_ENEMIES,										///< ignore all enemies - useful for ducking around corners, running away, etc
	NUM_DISPOSITIONS
}

enum GamePhase
{
	GAMEPHASE_WARMUP_ROUND,
	GAMEPHASE_PLAYING_STANDARD,
	GAMEPHASE_PLAYING_FIRST_HALF,
	GAMEPHASE_PLAYING_SECOND_HALF,
	GAMEPHASE_HALFTIME,
	GAMEPHASE_MATCH_ENDED,
	GAMEPHASE_MAX
}

enum C4MoveKind
{
	C4_None,
	C4_Retake,
	C4_Cover,
	C4_LooseGuard,
	C4_TGuard,
	C4_Return,
	C4_Contest,
	C4_Escape
}

enum struct C4Move
{
	C4MoveKind kind;
	int serial;
	int round;
	int team;
	int revision;
	int ref;
	float goal[3];
	float step[3];
	float baseline;
	float progressAt;
	float nextSampleAt;
	float lastSampleAt;
	float stalledDistance;
	CNavArea stationArea;
	int retries;
	bool reached;
	bool issued;
	bool lost;
	bool sampled;
	bool localDistance;
	bool recheck;
	bool stalled;
}

C4Move g_C4Move[MAXPLAYERS + 1];
int g_C4MoveTick[MAXPLAYERS + 1];
bool g_C4IssuingMove[MAXPLAYERS + 1];
bool g_C4MoveHook;

int g_DRRoundSerial;
#include <bot_nav_work>

enum LooseGuardStage
{
	LooseGuard_None,
	LooseGuard_Rank,
	LooseGuard_Build,
	LooseGuard_Spot,
	LooseGuard_Hold,
	LooseGuard_Failed
}

enum struct LooseGuard
{
	int generation;
	int serial;
	LooseGuardStage stage;
	BotNavStatus rankStatus;
	CNavArea rankArea;
	float eta;
	float approach[3];
	int cursor;
	int bestID;
	float bestDistance;
	float sightRefreshAt;
	float sightOrigin[3];
	float anchor[3];
}

enum struct LooseC4Spot
{
	int id;
	float position[3];
}

LooseGuard g_LooseGuard[MAXPLAYERS + 1];
int g_LooseGuardRef;
int g_LooseDropGeneration;
int g_LooseGuardGeneration;
int g_LooseGuardRound;
int g_LooseGuardRevision;
float g_LooseGuardOrigin[3];
float g_LooseGuardNextAt;
int g_LooseSightTick;
int g_LooseSightCount;
ArrayStack g_LooseGuardAreas;
ArrayList g_LooseGuardSpots;
bool g_LooseGuardBuilt;

#include <bot_demo_replays>
#include <bot_t_coordination>
#include <sl_mirage_score>
#include <sl_mirage_policy>
#include <sl_mirage_utility>

public Plugin myinfo =
{
	name = "BOT Improvement",
	author = "manico",
	description = "Improves bots and does other things.",
	version = "1.4.4",
	url = "http://steamcommunity.com/id/manico001"
};

public APLRes AskPluginLoad2(Handle myself, bool late, char[] error, int err_max)
{
	CreateNative("BB_FilterBotReactionButtons", Native_FilterBotReactionButtons);
	return APLRes_Success;
}

public any Native_FilterBotReactionButtons(Handle plugin, int numParams)
{
	return FilterBotReactionButtons(GetNativeCell(1), GetNativeCell(2));
}

public void OnPluginStart()
{
    MD_Init();
    g_cvGameMode = FindConVar("game_mode");
    g_cvGameType = FindConVar("game_type");
    g_cvRecoilScale = FindConVar("weapon_recoil_scale");
    g_cvMaxRounds = FindConVar("mp_maxrounds");
    g_cvOTMaxRounds = FindConVar("mp_overtime_maxrounds");
    g_cvHalftime = FindConVar("mp_halftime");
    g_cvCanClinch = FindConVar("mp_match_can_clinch");
    g_cvFreezeTime = FindConVar("mp_freezetime");
    g_cvRetakeSaveDebug = CreateConVar("bb_retake_save_debug", "0", "Log save state. 0=off, 1=save-active clients, 2=all live bots plus LookAt details.", _, true, 0.0, true, 2.0);
    g_cvForceSave = CreateConVar("bb_force_save", "0", "Force all bots into save behavior regardless of conditions.", _, true, 0.0, true, 1.0);
    g_cvAttackDebug = CreateConVar("bb_attack_debug", "0", "Log planted-bomb CT IN_ATTACK lifecycle. 0=off, 1=on.", _, true, 0.0, true, 1.0);
    g_cvReactionDebug = CreateConVar("bb_reaction_debug", "0", "Log bot reaction cycles and weapon fire. 0=off, 1=on.", _, true, 0.0, true, 1.0);
    g_cvTCoordDebug = CreateConVar("bb_t_coord_debug", "0", "Log T coordination decisions. 0=off, 1=on.", _, true, 0.0, true, 1.0);

    g_bIsCompetitive = (g_cvGameMode.IntValue == 1 && g_cvGameType.IntValue == 0);

    HookEventEx("round_prestart", OnRoundPreStart);
    HookEventEx("round_start", OnRoundStart);
    HookEventEx("round_end", OnRoundEnd);
    HookEventEx("round_freeze_end", OnFreezetimeEnd);
    HookEventEx("nav_blocked", OnBotNavBlocked, EventHookMode_PostNoCopy);
	HookEventEx("cs_win_panel_match", OnMatchWinPanel);

    HookEventEx("player_spawn", OnPlayerSpawn);
    HookEventEx("player_death", OnPlayerDeath);
    HookEventEx("player_team", OnPlayerTeam);
    HookEventEx("item_pickup", OnDropItemPickup);

    HookEventEx("weapon_zoom", OnWeaponZoom);
    HookEventEx("weapon_fire", OnWeaponFire);
    HookEventEx("smokegrenade_detonate", DR_EffectEvent);
    HookEventEx("flashbang_detonate", DR_EffectEvent);
    HookEventEx("hegrenade_detonate", DR_EffectEvent);
    HookEventEx("inferno_startburn", DR_EffectEvent);

    HookEventEx("bomb_planted", OnBombPlanted);
    HookEventEx("bomb_dropped", OnBombDropped);
    HookEventEx("bomb_pickup", OnBombPickup);
    HookEventEx("bomb_defused", OnBombDefused);
    HookEventEx("bomb_exploded", OnBombExploded);
    HookEventEx("bomb_beginplant", OnBombBeginPlant);
    HookEventEx("bomb_abortplant", OnBombAbortPlant);
    HookEventEx("player_jump", OnPlayerJump);

    PTaH(PTaH_WeaponCanUsePre, Hook, PTaH_WeaponCanUsePreHook);

    LoadSDK();
    LoadDetours();
	g_smHumanTeammateColors = new StringMap();
	Array_Fill(g_iPlayerColor, sizeof(g_iPlayerColor), -1);
	InitializeMapRuntime();

    RegServerCmd("team", Command_Team);
    RegConsoleCmd("sm_validate_bots", Command_ValidateBots);
}

public Action Command_Team(int iArgs)
{
    if (iArgs < 2)
    {
        PrintToServer("Usage: team <TeamName> <t|ct>");
        return Plugin_Handled;
    }

    char szTeam[32], szSide[8], szPath[PLATFORM_MAX_PATH];
    GetCmdArg(1, szTeam, sizeof(szTeam));
    GetCmdArg(2, szSide, sizeof(szSide));

    if (strcmp(szSide, "ct", false) != 0 && strcmp(szSide, "t", false) != 0)
    {
        PrintToServer("Invalid side: %s (use t or ct)", szSide);
        return Plugin_Handled;
    }

    BuildPath(Path_SM, szPath, sizeof(szPath), "configs/bot_rosters.txt");
    if (!FileExists(szPath))
    {
        PrintToServer("Configuration file not found: %s", szPath);
        return Plugin_Handled;
    }

    KeyValues hKv = new KeyValues("Teams");
    if (!hKv.ImportFromFile(szPath))
    {
        delete hKv;
        PrintToServer("Unable to parse configuration file: %s", szPath);
        return Plugin_Handled;
    }

    if (!hKv.JumpToKey(szTeam))
    {
        delete hKv;
        PrintToServer("Unknown team: %s", szTeam);
        return Plugin_Handled;
    }

    char szPlayers[256], szLogo[64];
    hKv.GetString("players", szPlayers, sizeof(szPlayers));
    hKv.GetString("logo", szLogo, sizeof(szLogo), "");
    delete hKv;

    ServerCommand("bot_kick %s all", szSide);

    char szPlayerNames[5][MAX_NAME_LENGTH];
    int iCount = ExplodeString(szPlayers, ",", szPlayerNames, sizeof(szPlayerNames), sizeof(szPlayerNames[]));

    for (int i = 0; i < iCount; i++)
    {
        TrimString(szPlayerNames[i]);
        if (szPlayerNames[i][0] != '\0')
        {
            ServerCommand("bot_add_%s \"%s\"", szSide, szPlayerNames[i]);
        }
    }

    int iLogoSlot = strcmp(szSide, "ct", false) == 0 ? 1 : 2;
    ServerCommand("mp_teamlogo_%d \"%s\"", iLogoSlot, szLogo);

    return Plugin_Handled;
}

public Action Command_ValidateBots(int iClient, int iArgs)
{
    char szPath[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, szPath, sizeof(szPath), "configs/bot_rosters.txt");
    if (!FileExists(szPath))
    {
        PrintToServer("[Validate] Configuration file not found: %s", szPath);
        return Plugin_Handled;
    }

    KeyValues hKv = new KeyValues("Teams");
    if (!hKv.ImportFromFile(szPath))
    {
        delete hKv;
        PrintToServer("[Validate] Unable to parse configuration file: %s", szPath);
        return Plugin_Handled;
    }

    if (!hKv.GotoFirstSubKey())
    {
        delete hKv;
        PrintToServer("[Validate] No teams found.");
        return Plugin_Handled;
    }

    int iMissing, iTotal;
    do
    {
        char szTeamName[64], szPlayers[256];
        hKv.GetSectionName(szTeamName, sizeof(szTeamName));
        hKv.GetString("players", szPlayers, sizeof(szPlayers));

        char szPlayerNames[5][MAX_NAME_LENGTH];
        int iCount = ExplodeString(szPlayers, ",", szPlayerNames, sizeof(szPlayerNames), sizeof(szPlayerNames[]));

        for (int i = 0; i < iCount; i++)
        {
            TrimString(szPlayerNames[i]);
            if (szPlayerNames[i][0] == '\0')
                continue;

            iTotal++;
            if (!IsNameInBotDatabase(szPlayerNames[i]))
            {
                PrintToServer("[Validate] MISSING: \"%s\" (team: %s) not found in bot_info.json", szPlayerNames[i], szTeamName);
                iMissing++;
            }
        }
    }
    while (hKv.GotoNextKey());

    delete hKv;
    PrintToServer("[Validate] Done. %d/%d players checked, %d missing from bot_info.json.", iTotal, iTotal, iMissing);
    return Plugin_Handled;
}

public void OnMapStart()
{
    MD_Reset();
    MD_LoadBundle();
    if (GameRules_GetProp("m_bBombPlanted") != 0) g_DRTPostPlantBlocked = true;
    RequestFrame(DR_LoadCatalogFrame);
	InitializeMapRuntime();
}

void HookPlayerResourceEntity()
{
	if (g_hPlayerResourceRetryTimer != null)
	{
		delete g_hPlayerResourceRetryTimer;
		g_hPlayerResourceRetryTimer = null;
	}

	if (g_iPlayerResourceEntity != -1 && IsValidEntity(g_iPlayerResourceEntity))
		SDKUnhook(g_iPlayerResourceEntity, SDKHook_ThinkPost, OnThinkPost);

	g_iPlayerResourceEntity = GetPlayerResourceEntity();
	if (g_iPlayerResourceEntity == -1 || !IsValidEntity(g_iPlayerResourceEntity))
	{
		g_iPlayerResourceEntity = -1;
		g_iPlayerResourceRetryCount = 0;
		g_bPlayerResourceRetryLogged = false;
		g_hPlayerResourceRetryTimer = CreateTimer(1.0, Timer_TryHookPlayerResourceEntity, _, TIMER_REPEAT);
		return;
	}

	SDKHook(g_iPlayerResourceEntity, SDKHook_ThinkPost, OnThinkPost);
	OnThinkPost(g_iPlayerResourceEntity);
}

void InitializeMapRuntime()
{
    g_iProfileRankOffset = FindSendPropInfo("CCSPlayerResource", "m_nPersonaDataPublicLevel");
    if (g_iProfileRankOffset == -1)
    {
        LogError("Failed to find m_nPersonaDataPublicLevel offset");
    }

    g_iPlayerColorOffset = FindSendPropInfo("CCSPlayerResource", "m_iCompTeammateColor");
    if (g_iPlayerColorOffset == -1)
    {
        LogError("Failed to find m_iCompTeammateColor offset");
    }

    g_bIsBombScenario = false;
    g_iBombsiteCount = 0;
    g_TSiteCount = 0;
    int iBombsiteEnt = -1;
    while ((iBombsiteEnt = FindEntityByClassname(iBombsiteEnt, "func_bomb_target")) != -1)
    {
        g_bIsBombScenario = true;
        RegisterTCoordSite(iBombsiteEnt);
        if (g_iBombsiteCount < 16)
        {
            GetEntPropVector(iBombsiteEnt, Prop_Send, "m_vecOrigin", g_fBombsitePositions[g_iBombsiteCount]);
            g_iBombsiteCount++;
        }
    }
    g_bIsHostageScenario = (FindEntityByClassname(-1, "func_hostage_rescue") != -1);

	if (g_hCheckPlayerTimer == null)
		g_hCheckPlayerTimer = CreateTimer(1.0, Timer_CheckPlayer, _, TIMER_REPEAT);

	if (g_hMoveToBombTimer == null)
		g_hMoveToBombTimer = CreateTimer(0.1, Timer_MoveToBomb, _, TIMER_REPEAT);

	HookPlayerResourceEntity();

	for (int i = 1; i <= MaxClients; i++)
	{
		if (IsClientInGame(i))
		{
			InitializeClientProfileData(i);
			SetPlayerTeammateColor(i);
		}
	}
}

public Action Timer_TryHookPlayerResourceEntity(Handle hTimer, any data)
{
	int iPlayerResource = GetPlayerResourceEntity();
	if (iPlayerResource == -1 || !IsValidEntity(iPlayerResource))
	{
		g_iPlayerResourceRetryCount++;
		if (!g_bPlayerResourceRetryLogged && g_iPlayerResourceRetryCount >= 30)
		{
			LogError("Failed to find player resource entity after %d retries", g_iPlayerResourceRetryCount);
			g_bPlayerResourceRetryLogged = true;
		}
		return Plugin_Continue;
	}

	g_iPlayerResourceEntity = iPlayerResource;
	g_iPlayerResourceRetryCount = 0;
	g_bPlayerResourceRetryLogged = false;
	SDKHook(g_iPlayerResourceEntity, SDKHook_ThinkPost, OnThinkPost);
	OnThinkPost(g_iPlayerResourceEntity);
	g_hPlayerResourceRetryTimer = null;
	return Plugin_Stop;
}

public Action Timer_CheckPlayer(Handle hTimer, any data)
{
	int iHalfRound = g_cvMaxRounds.IntValue / 2;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsFakeClient(i) || !IsPlayerAlive(i))
			continue;

		if (IsItMyChance(2.0))
		{
			FakeClientCommand(i, "+lookatweapon");
			FakeClientCommand(i, "-lookatweapon");
		}

		if (g_DropOrder[i].receiverSerial != 0)
			continue;

		bool bInBuyZone = view_as<bool>(GetEntProp(i, Prop_Send, "m_bInBuyZone"));
		if (!bInBuyZone)
			continue;

		int iAccount = GetEntProp(i, Prop_Send, "m_iAccount");
		int iTeam = GetClientTeam(i);
		int iArmor = GetEntProp(i, Prop_Data, "m_ArmorValue");
		bool bHasDefuser = view_as<bool>(GetEntProp(i, Prop_Send, "m_bHasDefuser"));
		bool bHasHelmet = view_as<bool>(GetEntProp(i, Prop_Send, "m_bHasHelmet"));
		int iPrimary = GetPlayerWeaponSlot(i, CS_SLOT_PRIMARY);

		char szCurrentWeapon[64];
		GetClientWeapon(i, szCurrentWeapon, sizeof(szCurrentWeapon));
		bool bDefaultPistol = IsDefaultPistol(szCurrentWeapon);

		bool bHasPrimary = IsValidEntity(iPrimary);
		int iFriendsWithPrimary = GetFriendsWithPrimary(i);

		if (g_iCurrentRound == 0 || g_iCurrentRound == iHalfRound)
		{
			int iRand = Math_GetRandomInt(1, 100);

			if (iRand <= 2)
				FakeClientCommand(i, "buy %s", (iTeam == CS_TEAM_CT) ? "elite" : "vest");
			else if (iRand <= 32)
				FakeClientCommand(i, "buy %s", (iTeam == CS_TEAM_CT) ? "defuser" : "p250");
			else if (iRand <= 92)
				FakeClientCommand(i, "buy vest");

			continue;
		}

		if (bHasPrimary || (iFriendsWithPrimary >= 1 && !bDefaultPistol))
		{
			if (iArmor < 50 || !bHasHelmet)
				FakeClientCommand(i, "buy vesthelm");

			if (iTeam == CS_TEAM_CT && !bHasDefuser)
				FakeClientCommand(i, "buy defuser");

			float fFreezeWindow = g_cvFreezeTime.FloatValue - 2.0;
			if (fFreezeWindow < 0.0)
				fFreezeWindow = 0.0;

			if (GetGameTime() - g_fRoundStart > fFreezeWindow && !g_bFreezetimeEnd)
			{
				FakeClientCommand(i, "buy smokegrenade");
				FakeClientCommand(i, "buy flashbang");
				FakeClientCommand(i, "buy flashbang");

				switch (Math_GetRandomInt(1, 3))
				{
					case 1: FakeClientCommand(i, "buy hegrenade");
					case 2: FakeClientCommand(i, "buy molotov");
					case 3:
					{
						FakeClientCommand(i, "buy hegrenade");
						FakeClientCommand(i, "buy molotov");
					}
				}
			}
		}
		else if (!IsTeamForcing(iTeam) && ((((iTeam == CS_TEAM_T) ? g_iAvgMoneyT : g_iAvgMoneyCT) < 3000 && iAccount > 2000 && !bHasPrimary) || iFriendsWithPrimary >= 1))
		{
			BuyEcoPistolAndGear(i, bDefaultPistol, iTeam, bHasDefuser);
		}
	}

	return Plugin_Continue;
}

bool IsBombMoveThrottled(int client, const float target[3], float now)
{
	return g_bBombMoveTargetValid[client] && now < g_fNextBombMoveAt[client]
		&& GetVectorDistance(g_fBombMoveTarget[client], target) < 16.0;
}

bool ThrottleBombMove(int iClient, const float fTarget[3])
{
	float fNow = GetGameTime();
	if (IsBombMoveThrottled(iClient, fTarget, fNow))
		return false;

	Array_Copy(fTarget, g_fBombMoveTarget[iClient], 3);
	g_bBombMoveTargetValid[iClient] = true;
	g_fNextBombMoveAt[iClient] = fNow + BOMB_MOVE_INTERVAL;
	return true;
}

void ClearC4Move(int client)
{
	C4Move empty;
	g_C4Move[client] = empty;
	CancelBotNavWork(client, BotNav_C4Progress);
}

bool C4MoveIdentityMatches(int client, int ref)
{
	return g_C4Move[client].kind != C4_None && g_C4Move[client].ref == ref
		&& g_C4Move[client].revision == g_BotNavRevision && g_C4Move[client].round == g_DRRoundSerial
		&& DR_IsClient(client) && g_C4Move[client].serial == GetClientSerial(client)
		&& g_C4Move[client].team == GetClientTeam(client);
}

bool C4MovementReady()
{
	return g_bFreezetimeEnd && DR_FormalRound() && !DR_Paused();
}

bool C4MovementInterrupted(int client)
{
	if (GetTask(client) == ESCAPE_FROM_FLAMES || GetEntityMoveType(client) == MOVETYPE_LADDER
		|| !(GetEntityFlags(client) & FL_ONGROUND) || BotMimic_IsPlayerMimicing(client)
		|| GetEntProp(client, Prop_Send, "m_bIsDefusing"))
		return true;

	if (g_bBombPlanted && GetClientTeam(client) == CS_TEAM_CT)
	{
		float pos[3];
		return ReadC4VisibleEnemy(client, pos) != -1;
	}
	return DR_VisibleEnemy(client);
}

bool C4StationKind(C4MoveKind kind)
{
	return kind == C4_TGuard || kind == C4_LooseGuard || kind == C4_Cover;
}

bool C4StationWithinTolerance(int client)
{
	float origin[3];
	GetClientAbsOrigin(client, origin);
	if (FloatAbs(origin[2] - g_C4Move[client].goal[2]) > 40.0
		|| GetVectorDistance(origin, g_C4Move[client].goal) > 72.0)
		return false;

	CNavArea area = BotNavEndpointArea(origin, BotNav_C4Progress, true);
	return area != INVALID_NAV_AREA && area == g_C4Move[client].stationArea
		&& (g_C4Move[client].kind != C4_LooseGuard || LooseGuardSightCurrent(client, origin));
}

bool C4MoveTargetCurrent(int client)
{
	int ref = g_C4Move[client].ref;
	C4MoveKind kind = g_C4Move[client].kind;
	if (kind == C4_LooseGuard)
		return LooseGuardRequestCurrent(client, ref);

	if (!g_bBombPlanted || ref != g_iPlantedBombRef)
		return false;
	int bomb = EntRefToEntIndex(ref);
	return IsValidEntity(bomb) && (kind != C4_Cover || HasRetakeCoverDuty(client, bomb, GetActiveCTDefuser(bomb)));
}

bool HoldC4Station(int client)
{
	return g_C4MoveHook && C4StationKind(g_C4Move[client].kind) && g_C4Move[client].reached
		&& C4MovementReady() && C4MoveIdentityMatches(client, g_C4Move[client].ref)
		&& !C4MovementInterrupted(client) && !g_bSaveActiveCache[client]
		&& C4MoveTargetCurrent(client) && C4StationWithinTolerance(client);
}

bool SampleC4Progress(C4Move move, float now, float remaining, bool local)
{
	if (!move.sampled || move.localDistance != local || move.baseline - remaining >= 24.0)
	{
		if (move.sampled && move.localDistance == local)
			move.retries = 0;
		move.sampled = true;
		move.localDistance = local;
		move.baseline = remaining;
		move.progressAt = now;
	}
	return now - move.progressAt >= 3.0;
}

BotNavStatus ReadC4Progress(int client, const float origin[3], const float goal[3], float step[3],
	float &remaining, float now)
{
	BotNavStatus status;
	int ref = g_C4Move[client].ref;
	if (ReadBotNavWork(client, BotNav_C4Progress, ref, origin, goal, step, remaining, status))
		return status;
	if (now >= g_C4Move[client].nextSampleAt)
	{
		g_C4Move[client].nextSampleAt = now + 1.0;
		QueueBotNavWork(client, BotNav_C4Progress, ref, goal);
	}
	return BotNav_Pending;
}

bool UpdateC4Move(int client, C4MoveKind kind, int ref, const float goal[3], const float step[3],
	BotNavStatus status, float remaining, float now)
{
	if (!C4MovementReady() || !DR_IsClient(client))
	{
		g_C4Move[client].sampled = false;
		return false;
	}

	if (!C4MoveIdentityMatches(client, ref) || g_C4Move[client].kind != kind
		|| GetVectorDistance(g_C4Move[client].goal, goal, true) > 0.01)
	{
		ClearC4Move(client);
		g_C4Move[client].kind = kind;
		g_C4Move[client].serial = GetClientSerial(client);
		g_C4Move[client].round = g_DRRoundSerial;
		g_C4Move[client].team = GetClientTeam(client);
		g_C4Move[client].revision = g_BotNavRevision;
		g_C4Move[client].ref = ref;
		Array_Copy(goal, g_C4Move[client].goal, 3);
	}

	if (C4MovementInterrupted(client))
	{
		g_C4Move[client].sampled = false;
		return false;
	}

	float origin[3], command[3];
	GetClientAbsOrigin(client, origin);
	Array_Copy(step, command, 3);
	float distance = GetVectorDistance(origin, goal);
	CNavArea area = BotNavEndpointArea(origin, BotNav_C4Progress, true);
	bool local = area != INVALID_NAV_AREA && area == BotNavEndpointArea(goal, BotNav_C4Progress, false)
		&& FloatAbs(origin[2] - goal[2]) <= 40.0;

	if (C4StationKind(kind) && local && (kind != C4_LooseGuard || LooseGuardSightCurrent(client, origin))
		&& (g_C4Move[client].reached ? distance <= 72.0 : status == BotNav_Reachable && distance <= 48.0))
	{
		g_C4Move[client].reached = true;
		g_C4Move[client].stationArea = area;
		g_C4Move[client].issued = false;
		g_C4Move[client].sampled = false;
		g_C4Move[client].retries = 0;
		g_C4Move[client].stalled = false;
		return false;
	}
	g_C4Move[client].reached = false;

	bool routeRechecked = g_C4Move[client].recheck;
	if (routeRechecked || (status == BotNav_Reachable && remaining < 0.0 && !local))
		status = ReadC4Progress(client, origin, goal, command, remaining, now);
	if (status == BotNav_Unreachable)
	{
		g_C4Move[client].stalled = true;
		g_C4Move[client].stalledDistance = -1.0;
		g_C4Move[client].issued = false;
		g_C4Move[client].sampled = false;
		return false;
	}
	if (status != BotNav_Reachable)
	{
		if (g_C4Move[client].sampled)
		{
			g_C4Move[client].progressAt += now - g_C4Move[client].lastSampleAt;
			g_C4Move[client].lastSampleAt = now;
		}
		return false;
	}

	if (local)
		remaining = distance;
	if (g_C4Move[client].stalled)
	{
		float previous = g_C4Move[client].stalledDistance;
		if (remaining < 0.0 || (previous >= 0.0 && local == g_C4Move[client].localDistance
			&& remaining > previous - 24.0))
			return false;
		g_C4Move[client].stalled = false;
		g_C4Move[client].retries = 0;
		g_C4Move[client].sampled = false;
	}
	bool stalled = remaining >= 0.0 && SampleC4Progress(g_C4Move[client], now, remaining, local);
	g_C4Move[client].lastSampleAt = now;
	if (stalled && !routeRechecked)
	{
		g_C4Move[client].sampled = false;
		if (g_C4Move[client].retries != 0)
		{
			g_C4Move[client].stalled = true;
			g_C4Move[client].stalledDistance = remaining;
			g_C4Move[client].issued = false;
			return false;
		}
		g_C4Move[client].recheck = true;
		g_C4Move[client].nextSampleAt = now;
		CancelBotNavWork(client, BotNav_C4Progress);
		ReadC4Progress(client, origin, goal, command, remaining, now);
		return false;
	}

	DR_YieldApproachingGrenadeToC4(client);
	if (!g_C4Move[client].issued && !routeRechecked && kind == C4_Retake
		&& (GetTask(client) == FIND_TICKING_BOMB || GetTask(client) == DEFUSE_BOMB))
	{
		float velocity[3];
		GetEntPropVector(client, Prop_Data, "m_vecAbsVelocity", velocity);
		if (GetVectorLength(velocity, true) > 400.0)
		{
			Array_Copy(command, g_C4Move[client].step, 3);
			g_C4Move[client].issued = true;
			return false;
		}
	}

	if (GetClientTeam(client) == CS_TEAM_T)
		TraceTC4MoveInput(client, kind, origin, command, now, routeRechecked);

	bool completedHop = g_C4Move[client].issued && GetVectorDistance(origin, g_C4Move[client].step) <= 48.0
		&& GetVectorDistance(g_C4Move[client].step, command) >= 16.0;
	if (g_C4Move[client].issued && !g_C4Move[client].lost && !routeRechecked && !completedHop)
		return false;

	int tick = GetGameTickCount();
	if (g_C4MoveTick[client] == tick || IsBombMoveThrottled(client, command, now))
		return false;

	g_C4MoveTick[client] = tick;
	Array_Copy(command, g_C4Move[client].step, 3);
	Array_Copy(command, g_fBombMoveTarget[client], 3);
	g_bBombMoveTargetValid[client] = true;
	g_fNextBombMoveAt[client] = now + BOMB_MOVE_INTERVAL;
	g_C4Move[client].issued = true;
	g_C4Move[client].lost = false;
	g_C4Move[client].recheck = false;
	if (routeRechecked)
		g_C4Move[client].retries++;
	if (GetClientTeam(client) == CS_TEAM_T)
		TraceTCoordMove(client, kind == C4_Escape ? "escape_due" : "guard_due", "selected", command);
	g_C4IssuingMove[client] = true;
	BotMoveTo(client, command, FASTEST_ROUTE);
	g_C4IssuingMove[client] = false;
	return true;
}

void ResetClientBombMove(int iClient)
{
	if (iClient < 1 || iClient > MaxClients)
		return;

	g_bBombMoveTargetValid[iClient] = false;
	g_fNextBombMoveAt[iClient] = 0.0;
	g_fBombMoveTarget[iClient][0] = 0.0;
	g_fBombMoveTarget[iClient][1] = 0.0;
	g_fBombMoveTarget[iClient][2] = 0.0;
}

void BuyEcoPistolAndGear(int iClient, bool bDefaultPistol, int iTeam, bool bHasDefuser)
{
	if (bDefaultPistol)
	{
		switch (Math_GetRandomInt(1, 5))
		{
			case 1: FakeClientCommand(iClient, "buy p250");
			case 2: FakeClientCommand(iClient, "buy tec9");
			case 3: FakeClientCommand(iClient, "buy deagle");
		}
	}
	else
	{
		switch (Math_GetRandomInt(1, 20))
		{
			case 1: FakeClientCommand(iClient, "buy vest");
			case 10: FakeClientCommand(iClient, "buy %s", (iTeam == CS_TEAM_CT && !bHasDefuser) ? "defuser" : "vest");
		}
	}
}

bool IsBotReplayControlled(int client)
{
	return DR_IsReserved(client) || DR_OwnsGrenade(client) || BotMimic_IsPlayerMimicing(client);
}

void ResetLooseGuardAssignments()
{
	for (int client = 1; client <= MaxClients; client++)
	{
		CancelBotNavWork(client, BotNav_CTLooseGuard);
		g_LooseGuard[client].stage = LooseGuard_None;
		if (g_C4Move[client].kind == C4_LooseGuard)
			ClearC4Move(client);
	}
	delete g_LooseGuardAreas;
	delete g_LooseGuardSpots;
	g_LooseGuardBuilt = false;
	g_LooseGuardNextAt = 0.0;
	g_LooseGuardGeneration = g_LooseDropGeneration;
}

void ClearLooseC4Guards()
{
	if (g_LooseGuardRef == 0)
		return;
	g_LooseGuardRef = 0;
	g_LooseDropGeneration++;
	ResetLooseGuardAssignments();
}

bool LooseGuardKnown()
{
	return g_LooseGuardRef != 0 && !g_bBombPlanted && !g_TCoordResolved
		&& g_LooseGuardRound == g_DRRoundSerial && g_LooseGuardRevision == g_BotNavRevision;
}

bool LooseGuardPositionCurrent()
{
	if (!LooseGuardKnown() || g_LooseGuardGeneration != g_LooseDropGeneration)
		return false;
	int bomb = EntRefToEntIndex(g_LooseGuardRef);
	if (!IsLooseBombOnGround(bomb))
		return false;
	float pos[3];
	GetEntPropVector(bomb, Prop_Send, "m_vecOrigin", pos);
	return GetVectorDistance(pos, g_LooseGuardOrigin) <= 72.0;
}

void ObserveLooseC4(int client, int bomb)
{
	if (!C4MovementReady() || g_bBombPlanted || !g_bIsBombScenario || g_TCoordResolved
		|| !DR_IsClient(client) || GetClientTeam(client) != CS_TEAM_CT || !IsLooseBombOnGround(bomb))
		return;

	int ref = EntIndexToEntRef(bomb);
	float position[3];
	GetEntPropVector(bomb, Prop_Send, "m_vecOrigin", position);
	if (LooseGuardKnown() && ref == g_LooseGuardRef && GetVectorDistance(position, g_LooseGuardOrigin) <= 72.0)
		return;
	g_LooseDropGeneration++;
	g_LooseGuardRound = g_DRRoundSerial;
	g_LooseGuardRevision = g_BotNavRevision;
	g_LooseGuardRef = ref;
	Array_Copy(position, g_LooseGuardOrigin, 3);
}

bool LooseGuardClientCurrent(int client)
{
	return DR_IsClient(client) && GetClientTeam(client) == CS_TEAM_CT
		&& g_LooseGuard[client].serial == GetClientSerial(client)
		&& g_LooseGuard[client].generation == g_LooseDropGeneration;
}

bool LooseGuardRequestCurrent(int client, int ref)
{
	return C4MovementReady() && ref == g_LooseGuardRef && LooseGuardPositionCurrent()
		&& LooseGuardClientCurrent(client) && g_LooseGuard[client].stage != LooseGuard_None
		&& g_LooseGuard[client].stage != LooseGuard_Failed;
}

bool IsLooseGuardNeighborhoodRequest(int client)
{
	return g_LooseGuard[client].stage == LooseGuard_Build;
}

bool BuildLooseGuardNeighborhood(CNavArea area)
{
	if (area == INVALID_NAV_AREA)
		return false;
	g_LooseGuardAreas = NavMesh_CollectSurroundingAreas(area, 500.0, StepHeight, 100.0);
	g_LooseGuardSpots = new ArrayList(sizeof(LooseC4Spot));
	return true;
}

bool LooseGuardSightCurrent(int client, const float position[3])
{
	return g_LooseGuard[client].sightRefreshAt > 0.0
		&& GetVectorDistance(position, g_LooseGuard[client].sightOrigin, true) <= 16.0 * 16.0;
}

void RememberLooseGuardSight(int client, const float position[3], float now)
{
	Array_Copy(position, g_LooseGuard[client].sightOrigin, 3);
	g_LooseGuard[client].sightRefreshAt = now + 0.5;
}

bool LooseGuardHasSight(const float position[3])
{
	float distance = GetVectorDistance(position, g_LooseGuardOrigin);
	if (distance < 80.0 || distance > 500.0 || TGuardFireNear(position))
		return false;
	float eyes[3], bomb[3];
	Array_Copy(position, eyes, 3);
	eyes[2] += HalfHumanHeight;
	Array_Copy(g_LooseGuardOrigin, bomb, 3);
	bomb[2] += 4.0;
	return IsPointVisible(eyes, bomb);
}

bool LooseGuardSpotFree(int client, const float position[3])
{
	for (int other = 1; other <= MaxClients; other++)
		if (other != client && g_LooseGuard[other].stage == LooseGuard_Hold && LooseGuardClientCurrent(other)
			&& GetVectorDistance(position, g_LooseGuard[other].anchor) < 80.0)
			return false;
	return true;
}

void ResetLooseSightBudget(int tick)
{
	if (g_LooseSightTick == tick)
		return;
	g_LooseSightTick = tick;
	g_LooseSightCount = 0;
}

void PumpLooseGuardSight(int tick)
{
	if (!C4MovementReady() || g_LooseGuardAreas == null || !LooseGuardPositionCurrent())
		return;
	ResetLooseSightBudget(tick);
	int scanBudget = GetGameTime() >= g_LooseGuardNextAt ? 2 : 4;
	while (g_LooseSightCount < scanBudget && !g_LooseGuardAreas.Empty)
	{
		g_LooseSightCount++;
		CNavArea area = CNavArea(g_LooseGuardAreas.Pop());
		LooseC4Spot spot;
		if (area.GetCenter(spot.position) && LooseGuardHasSight(spot.position))
		{
			spot.id = area.ID;
			g_LooseGuardSpots.PushArray(spot, sizeof(spot));
		}
	}
	if (g_LooseGuardAreas.Empty)
	{
		delete g_LooseGuardAreas;
		g_LooseGuardBuilt = true;
	}
}

void QueueNextLooseGuardSpot(int client)
{
	if (g_LooseGuardSpots == null || g_LooseGuard[client].cursor >= g_LooseGuardSpots.Length)
		return;
	LooseC4Spot spot;
	g_LooseGuardSpots.GetArray(g_LooseGuard[client].cursor, spot, sizeof(spot));
	QueueBotNavWork(client, BotNav_CTLooseGuard, g_LooseGuardRef, spot.position);
}

void ConsumeLooseGuardRoute(int client, BotNavWork work)
{
	if (!LooseGuardRequestCurrent(client, work.targetRef))
		return;
	switch (g_LooseGuard[client].stage)
	{
		case LooseGuard_Rank:
		{
			g_LooseGuard[client].rankArea = work.startArea;
			g_LooseGuard[client].rankStatus = work.status;
			g_LooseGuard[client].eta = work.distance;
			Array_Copy(work.resultPosition, g_LooseGuard[client].approach, 3);
		}
		case LooseGuard_Build:
		{
			g_LooseGuard[client].stage = LooseGuard_Spot;
			if (work.status == BotNav_Unreachable)
				g_LooseGuardBuilt = true;
		}
		case LooseGuard_Spot:
		{
			LooseC4Spot spot;
			g_LooseGuardSpots.GetArray(g_LooseGuard[client].cursor++, spot, sizeof(spot));
			if (work.status == BotNav_Reachable && LooseGuardSpotFree(client, spot.position)
				&& (g_LooseGuard[client].bestID == 0 || work.distance < g_LooseGuard[client].bestDistance
					|| (work.distance == g_LooseGuard[client].bestDistance && spot.id < g_LooseGuard[client].bestID)))
			{
				g_LooseGuard[client].bestID = spot.id;
				g_LooseGuard[client].bestDistance = work.distance;
				Array_Copy(spot.position, g_LooseGuard[client].anchor, 3);
			}
			QueueNextLooseGuardSpot(client);
		}
		case LooseGuard_Hold:
		{
			UpdateC4Move(client, C4_LooseGuard, work.targetRef, work.destination, work.destination,
				work.status, work.distance, work.checkedAt);
		}
	}
}

void SetLooseGuardStation(int client, const float position[3], float now)
{
	Array_Copy(position, g_LooseGuard[client].anchor, 3);
	g_LooseGuard[client].stage = LooseGuard_Hold;
	CancelBotNavWork(client, BotNav_CTLooseGuard);
	float origin[3], target[3], distance;
	GetClientAbsOrigin(client, origin);
	BotNavStatus status = RequestBotNavWork(client, BotNav_CTLooseGuard, g_LooseGuardRef,
		origin, position, target, distance);
	UpdateC4Move(client, C4_LooseGuard, g_LooseGuardRef, position, position, status, distance, now);
	DR_YieldApproachingGrenadeToC4(client);
}

void PlanLooseC4Guards(float now)
{
	if (!C4MovementReady() || g_LooseGuardRef == 0)
		return;
	if (g_LooseGuardGeneration != g_LooseDropGeneration)
		ResetLooseGuardAssignments();
	if (!LooseGuardPositionCurrent())
	{
		ClearLooseC4Guards();
		return;
	}
	if (now < g_LooseGuardNextAt)
		return;
	g_LooseGuardNextAt = now + 0.25;
	UpdateTGuardFirePoints();

	int slots = 2, selecting, best;
	bool pending;
	for (int client = 1; client <= MaxClients; client++)
	{
		if (!LooseGuardClientCurrent(client) && g_LooseGuard[client].stage != LooseGuard_None)
		{
			g_LooseGuard[client].stage = LooseGuard_None;
			CancelBotNavWork(client, BotNav_CTLooseGuard);
			ClearC4Move(client);
		}
		if (!DR_IsClient(client) || GetClientTeam(client) != CS_TEAM_CT)
			continue;
		LooseGuardStage stage = g_LooseGuard[client].stage;
		float origin[3];
		GetClientAbsOrigin(client, origin);
		if (stage == LooseGuard_Hold)
		{
			bool failedSight;
			float fromAnchor = GetVectorDistance(origin, g_LooseGuard[client].anchor);
			if (fromAnchor <= 72.0 && !C4MovementInterrupted(client)
				&& (now >= g_LooseGuard[client].sightRefreshAt || !LooseGuardSightCurrent(client, origin)))
			{
				ResetLooseSightBudget(GetGameTickCount());
				if (g_LooseSightCount < 4)
				{
					g_LooseSightCount++;
					g_LooseGuard[client].sightRefreshAt = 0.0;
					if (LooseGuardHasSight(origin))
						RememberLooseGuardSight(client, origin, now);
					else
						failedSight = fromAnchor <= 16.0;
				}
			}
			if (!failedSight && !g_C4Move[client].stalled && !TGuardFireNear(g_LooseGuard[client].anchor)
				&& !ShouldSaveInsteadOfRetake(client))
			{
				if (g_C4Move[client].reached && C4StationWithinTolerance(client))
				{
					slots--;
					continue;
				}
				float distance, step[3];
				BotNavStatus status = RequestBotNavWork(client, BotNav_CTLooseGuard, g_LooseGuardRef,
					origin, g_LooseGuard[client].anchor, step, distance);
				UpdateC4Move(client, C4_LooseGuard, g_LooseGuardRef, g_LooseGuard[client].anchor,
					g_LooseGuard[client].anchor, status, distance, now);
				slots--;
				continue;
			}
			ClearC4Move(client);
			CancelBotNavWork(client, BotNav_CTLooseGuard);
			g_LooseGuard[client].stage = LooseGuard_Failed;
			g_LooseGuard[client].rankArea = BotNavEndpointArea(origin, BotNav_CTLooseGuard, true);
			continue;
		}
		if (stage == LooseGuard_Build || stage == LooseGuard_Spot)
		{
			if (ShouldSaveInsteadOfRetake(client) || IsBotReplayControlled(client))
			{
				CancelBotNavWork(client, BotNav_CTLooseGuard);
				g_LooseGuard[client].stage = LooseGuard_None;
				continue;
			}
			selecting = client;
			slots--;
			continue;
		}
		if (slots <= 0 || C4MovementInterrupted(client) || IsBotReplayControlled(client)
			|| ShouldSaveInsteadOfRetake(client))
			continue;

		CNavArea area = BotNavEndpointArea(origin, BotNav_CTLooseGuard, true);
		if (stage == LooseGuard_None || (stage == LooseGuard_Failed && area != g_LooseGuard[client].rankArea)
			|| (stage == LooseGuard_Rank && g_LooseGuard[client].rankStatus != BotNav_Pending
				&& area != g_LooseGuard[client].rankArea))
		{
			LooseGuard guard;
			guard.generation = g_LooseDropGeneration;
			guard.serial = GetClientSerial(client);
			guard.stage = LooseGuard_Rank;
			guard.rankArea = area;
			g_LooseGuard[client] = guard;
			QueueBotNavWork(client, BotNav_CTLooseGuard, g_LooseGuardRef, g_LooseGuardOrigin);
		}
		if (g_LooseGuard[client].stage != LooseGuard_Rank)
			continue;
		if (g_LooseGuard[client].rankStatus == BotNav_Pending)
			pending = true;
		else if (g_LooseGuard[client].rankStatus == BotNav_Reachable
			&& (!best || g_LooseGuard[client].eta < g_LooseGuard[best].eta
				|| (g_LooseGuard[client].eta == g_LooseGuard[best].eta
					&& g_LooseGuard[client].serial < g_LooseGuard[best].serial)))
			best = client;
	}

	if (selecting == 0)
	{
		if (slots <= 0 || pending || best == 0)
			return;
		float origin[3];
		GetClientAbsOrigin(best, origin);
		ResetLooseSightBudget(GetGameTickCount());
		if (g_LooseSightCount < 4)
		{
			g_LooseSightCount++;
			if (LooseGuardSpotFree(best, origin) && LooseGuardHasSight(origin))
			{
				RememberLooseGuardSight(best, origin, now);
				SetLooseGuardStation(best, origin, now);
				return;
			}
		}
		selecting = best;
		g_LooseGuard[best].stage = LooseGuard_Spot;
		if (!g_LooseGuardBuilt && g_LooseGuardAreas == null)
		{
			g_LooseGuard[best].stage = LooseGuard_Build;
			QueueBotNavWork(best, BotNav_CTLooseGuard, g_LooseGuardRef, g_LooseGuardOrigin);
			return;
		}
	}
	if (!g_LooseGuardBuilt || g_LooseGuard[selecting].stage == LooseGuard_Build
		|| C4MovementInterrupted(selecting) || ShouldSaveInsteadOfRetake(selecting))
		return;

	int count = g_LooseGuardSpots == null ? 0 : g_LooseGuardSpots.Length;
	int cursor = g_LooseGuard[selecting].cursor;
	if (cursor < count)
	{
		if (g_BotNavWork[selecting][BotNav_CTLooseGuard].status != BotNav_Pending)
			QueueNextLooseGuardSpot(selecting);
		return;
	}
	float anchor[3];
	Array_Copy(g_LooseGuard[selecting].anchor, anchor, 3);
	if (g_LooseGuard[selecting].bestID != 0 && LooseGuardSpotFree(selecting, anchor) && !TGuardFireNear(anchor))
	{
		SetLooseGuardStation(selecting, anchor, now);
		return;
	}
	Array_Copy(g_LooseGuard[selecting].approach, anchor, 3);
	if (GetVectorDistance(anchor, g_LooseGuardOrigin) >= 80.0 && LooseGuardSpotFree(selecting, anchor)
		&& !TGuardFireNear(anchor))
	{
		SetLooseGuardStation(selecting, anchor, now);
		return;
	}
	g_LooseGuard[selecting].stage = LooseGuard_Failed;
	CancelBotNavWork(selecting, BotNav_CTLooseGuard);
}

bool CanRescueLooseBomb(int client)
{
	if (!DR_IsClient(client) || GetClientTeam(client) != CS_TEAM_T
		|| IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4)))
		return false;

	TaskType task = GetTask(client);
	return task != ESCAPE_FROM_FLAMES && task != ESCAPE_FROM_BOMB && !IsBotPlantingOrDefusing(client)
		&& !IsBotReplayControlled(client) && !DR_VisibleEnemy(client)
		&& GetEntData(client, g_iBotNearbyEnemiesOffset) == 0 && !ShouldSaveInsteadOfRetake(client);
}

void ClearLooseBombRescue(bool refresh = false)
{
	ResetLooseBombSearch();
	int serial = g_iLooseBombRescueSerial;
	int client = GetClientFromSerial(serial);
	if (client > 0) CancelBotNavWork(client, BotNav_LooseBomb);
	g_iLooseBombRescueSerial = 0;
	g_iLooseBombRescueRef = 0;
	if (refresh && serial != 0)
	{
		DataPack data = new DataPack();
		data.WriteCell(serial);
		data.WriteCell(g_DRRoundSerial);
		RequestFrame(RefreshReleasedBombRescuer, data);
	}
}

void ClearClientLooseBombState(int client)
{
	if (!IsClientConnected(client))
		return;

	int serial = GetClientSerial(client);
	if (serial == g_iLooseBombRescueSerial)
		ClearLooseBombRescue();
	if (serial == g_iLooseBombDropperSerial)
		g_iLooseBombDropperSerial = 0;
}

public void RefreshReleasedBombRescuer(DataPack data)
{
	data.Reset();
	int serial = data.ReadCell();
	int round = data.ReadCell();
	delete data;

	int client = GetClientFromSerial(serial);
	if (round != g_DRRoundSerial || serial == g_iLooseBombRescueSerial || !DR_FormalRound()
		|| !g_bFreezetimeEnd || DR_Paused() || g_bBombPlanted || !CanRescueLooseBomb(client))
		return;

	ResetClientBombMove(client);
	DR_ReevaluateNativeTask(client);
}

void ResetClientBombTiming(int client)
{
	ClearC4Move(client);
	CancelBotNavWork(client, BotNav_BombTravel);
	CancelBotNavWork(client, BotNav_BombEscape);
	CancelBotNavWork(client, BotNav_RetakeCover);
	g_BombEscape[client].nextSearchAt = 0.0;
	g_BombEscape[client].reachable = false;
	g_BombEscape[client].unreachable = false;
	g_BombEscape[client].active = false;
	g_BombEscape[client].foundCover = false;
	g_BombEscape[client].hasCover = false;
	g_BombEscape[client].safe = false;
	g_bRetakeTooLate[client] = false;
	g_bRetakeMustRun[client] = false;
	g_RetakeYieldKitSerial[client] = 0;
	g_bHoldDefuse[client] = false;
	ResetClientBombMove(client);
}

void ResetBombTiming()
{
	g_RetakeLead.kitSerial = 0;
	g_iPlantedBombRef = 0;
	g_fNextBombPlanAt = 0.0;
	g_fBombBlastRadius = 0.0;
	for (int client = 1; client <= MaxClients; client++)
		ResetClientBombTiming(client);
}

public Action OnPlantedBombUse(int bomb, int activator, int caller, UseType type, float value)
{
	if (!g_bBombPlanted || !g_bFreezetimeEnd || EntRefToEntIndex(g_iPlantedBombRef) != bomb
		|| !GetEntProp(bomb, Prop_Send, "m_bBombTicking") || !DR_FormalRound() || DR_Paused()
		|| !CanPlanBombMovement(activator) || GetClientTeam(activator) != CS_TEAM_CT
		|| GetEntProp(activator, Prop_Send, "m_bIsDefusing"))
		return Plugin_Continue;

	int defuser = GetActiveCTDefuser(bomb);
	if (defuser != 0 && defuser != activator && IsDefuseInTime(bomb))
		return Plugin_Handled;
	return !GetEntProp(activator, Prop_Send, "m_bHasDefuser") && ShouldYieldToRetakeKit(activator, bomb)
		? Plugin_Handled : Plugin_Continue;
}

int GetActivePlantedBomb()
{
	if (!g_bBombPlanted)
		return -1;

	if (g_iPlantedBombRef != 0)
	{
		int cached = EntRefToEntIndex(g_iPlantedBombRef);
		if (IsValidEntity(cached) && GetEntProp(cached, Prop_Send, "m_bBombTicking"))
			return cached;
	}
	int bomb = -1;
	while ((bomb = FindEntityByClassname(bomb, "planted_c4")) != -1)
	{
		if (GetEntProp(bomb, Prop_Send, "m_bBombTicking"))
		{
			g_iPlantedBombRef = EntIndexToEntRef(bomb);
			SDKHook(bomb, SDKHook_Use, OnPlantedBombUse);
			GetEntPropVector(bomb, Prop_Send, "m_vecOrigin", g_fBombPos);
			return bomb;
		}
	}
	g_iPlantedBombRef = 0;
	return -1;
}

BotNavStatus GetBombTravelEstimate(int client, float &distance, float &seconds)
{
	if (GetActivePlantedBomb() == -1)
		return BotNav_Unreachable;

	float origin[3], target[3];
	GetClientAbsOrigin(client, origin);
	BotNavStatus status = RequestBotNavWork(client, BotNav_BombTravel, g_iPlantedBombRef, origin, g_fBombPos,
		target, distance);
	if (status == BotNav_Reachable)
		seconds = distance / 210.0;
	return status;
}

float GetDefuseDuration(int client)
{
	return GetEntProp(client, Prop_Send, "m_bHasDefuser") ? 5.0 : 10.0;
}

int GetActiveCTDefuser(int bomb)
{
	int client = GetEntPropEnt(bomb, Prop_Send, "m_hBombDefuser");
	if (!IsValidClient(client) || !IsPlayerAlive(client) || GetClientTeam(client) != CS_TEAM_CT
		|| !GetEntProp(client, Prop_Send, "m_bIsDefusing"))
		return 0;
	return client;
}

bool IsDefuseInTime(int bomb)
{
	float end = GetEntPropFloat(bomb, Prop_Send, "m_flDefuseCountDown");
	return end > 0.0 && end < GetEntPropFloat(bomb, Prop_Send, "m_flC4Blow");
}

BotNavStatus GetRetakeReplayBudget(int client)
{
	int bomb = GetActivePlantedBomb();
	if (bomb == -1)
		return BotNav_Unreachable;
	float timeLeft = GetEntPropFloat(bomb, Prop_Send, "m_flC4Blow") - GetGameTime();
	if (timeLeft < 20.0)
		return BotNav_Unreachable;

	float distance, seconds;
	BotNavStatus status = GetBombTravelEstimate(client, distance, seconds);
	if (status != BotNav_Reachable)
		return status;
	return distance <= 1000.0 && timeLeft > seconds + GetDefuseDuration(client) + 8.0
		? BotNav_Reachable : BotNav_Unreachable;
}

void ResetLooseBombSearch()
{
	if (g_iLooseBombSearchRef == 0) return;
	int client = GetClientFromSerial(g_iLooseBombSearchSerial);
	if (client > 0) CancelBotNavWork(client, BotNav_LooseBomb);
	g_iLooseBombSearchRef = 0;
	g_iLooseBombSearchSerial = 0;
	Array_Fill(g_iLooseBombTriedSerial, MaxClients + 1, 0);
}

int FindNextLooseBombRescuer(const float bombPosition[3])
{
	int selected = 0;
	float bestDistance, origin[3];
	for (int client = 1; client <= MaxClients; client++)
	{
		if (!CanRescueLooseBomb(client) || g_iLooseBombTriedSerial[client] == GetClientSerial(client))
			continue;
		GetClientAbsOrigin(client, origin);
		float distance = GetVectorDistance(origin, bombPosition, true);
		if (selected == 0 || distance < bestDistance)
		{
			selected = client;
			bestDistance = distance;
		}
	}
	return selected;
}

void UpdateLooseBombRescue(float now)
{
	if (!g_bIsBombScenario || !DR_FormalRound() || !g_bFreezetimeEnd || DR_Paused())
		return;
	if (GetRoundTimeLeft() >= 45.0)
	{
		ClearLooseBombRescue(true);
		return;
	}
	if (now < g_fNextLooseBombRescueAt)
		return;

	int bomb = FindLooseBomb();
	if (bomb == -1)
	{
		ClearLooseBombRescue(true);
		g_fNextLooseBombRescueAt = now + BOMB_MOVE_INTERVAL;
		return;
	}

	int bombRef = EntIndexToEntRef(bomb);
	float bombPosition[3], origin[3], target[3], distance;
	GetEntPropVector(bomb, Prop_Send, "m_vecOrigin", bombPosition);
	int previous = GetClientFromSerial(g_iLooseBombRescueSerial);
	int triedSerial = 0;
	if (g_iLooseBombRescueRef == bombRef && CanRescueLooseBomb(previous))
	{
		GetClientAbsOrigin(previous, origin);
		BotNavStatus status = RequestBotNavWork(previous, BotNav_LooseBomb, bombRef, origin, bombPosition, target, distance);
		if (status == BotNav_Pending)
			return;
		if (status == BotNav_Reachable)
		{
			g_fNextLooseBombRescueAt = now + BOMB_MOVE_INTERVAL;
			if (ThrottleBombMove(previous, bombPosition))
				BotMoveTo(previous, bombPosition, FASTEST_ROUTE);
			return;
		}
		triedSerial = GetClientSerial(previous);
	}
	if (g_iLooseBombRescueSerial != 0)
		ClearLooseBombRescue(true);
	if (g_iLooseBombSearchRef != bombRef)
	{
		ResetLooseBombSearch();
		g_iLooseBombSearchRef = bombRef;
		if (triedSerial != 0)
			g_iLooseBombTriedSerial[previous] = triedSerial;
	}

	for (;;)
	{
		int client = GetClientFromSerial(g_iLooseBombSearchSerial);
		if (!CanRescueLooseBomb(client))
		{
			client = FindNextLooseBombRescuer(bombPosition);
			if (client == 0) break;
			g_iLooseBombSearchSerial = GetClientSerial(client);
		}

		GetClientAbsOrigin(client, origin);
		BotNavStatus status = RequestBotNavWork(client, BotNav_LooseBomb, bombRef, origin, bombPosition, target, distance);
		if (status == BotNav_Pending)
			return;
		g_iLooseBombTriedSerial[client] = g_iLooseBombSearchSerial;
		if (status == BotNav_Reachable)
		{
			g_iLooseBombRescueSerial = g_iLooseBombSearchSerial;
			g_iLooseBombRescueRef = bombRef;
			if (ThrottleBombMove(client, bombPosition))
				BotMoveTo(client, bombPosition, FASTEST_ROUTE);
			break;
		}
		g_iLooseBombSearchSerial = 0;
	}
	ResetLooseBombSearch();
	g_fNextLooseBombRescueAt = now + BOMB_MOVE_INTERVAL;
}

bool CanPlanBombMovement(int client)
{
	return DR_IsClient(client) && GetTask(client) != ESCAPE_FROM_FLAMES && !IsBotReplayControlled(client)
		&& (GetClientTeam(client) != CS_TEAM_T || g_bBombPlanted || !MD_Busy(client))
		&& !DR_VisibleEnemy(client) && GetEntityMoveType(client) != MOVETYPE_LADDER;
}

bool CanLeadRetake(int client)
{
	return DR_IsClient(client) && GetClientTeam(client) == CS_TEAM_CT
		&& !(g_C4Move[client].stalled && C4MoveIdentityMatches(client, g_iPlantedBombRef))
		&& !C4MovementInterrupted(client) && !DR_IsReserved(client) && !IsCTCommittedToSave(client);
}

float GetRetakeYieldMinTime(float travelTime)
{
	float requiredTime = travelTime + 6.5;
	return requiredTime < BOMB_RETAKE_YIELD_MIN_TIME ? BOMB_RETAKE_YIELD_MIN_TIME : requiredTime;
}

void PublishRetakeLeadEstimate(int client, BotNavStatus status, float distance, float now)
{
	if (g_RetakeLead.kitSerial != GetClientSerial(client))
		return;

	if (status == BotNav_Unreachable)
		g_RetakeLead.kitSerial = 0;
	else if (status == BotNav_Reachable)
	{
		g_RetakeLead.minTimeLeft = GetRetakeYieldMinTime(distance / 210.0);
		g_RetakeLeadSampleAt = now;
	}
}

bool ShouldYieldToRetakeKit(int client, int bomb)
{
	int serial = g_RetakeYieldKitSerial[client];
	if (serial == 0 || serial != g_RetakeLead.kitSerial
		|| GetEntPropFloat(bomb, Prop_Send, "m_flC4Blow") - GetGameTime() <= g_RetakeLead.minTimeLeft)
		return false;

	int kit = GetClientFromSerial(serial);
	return CanLeadRetake(kit) && GetDefuseDuration(kit) == 5.0;
}

float GetMapBombBlastRadius()
{
	int parameters = FindEntityByClassname(-1, "info_map_parameters");
	float radius = IsValidEntity(parameters) ? GetEntDataFloat(parameters, g_iMapBombRadiusOffset) : 500.0;
	return radius * 3.5;
}

BotNavStatus FindBombEscapeRoute(const float origin[3], const float danger[3], CNavArea start, float target[3], float &distance)
{
	if (g_fBombBlastRadius <= 0.0)
		return BotNav_Retry;

	float startCenter[3];
	if (start == INVALID_NAV_AREA || !start.GetCenter(startCenter))
		return BotNav_Retry;

	ArrayStack areas = NavMesh_CollectSurroundingAreas(start, 6000.0, StepHeight, 100.0);
	if (areas == null)
		return BotNav_Retry;

	float firstLeg = GetVectorDistance(origin, startCenter);
	bool found = false, preferred = false, timely = false, complete = !areas.Empty;
	float timeLeft = GetEntPropFloat(EntRefToEntIndex(g_iPlantedBombRef), Prop_Send, "m_flC4Blow") - GetGameTime();
	float center[3];
	while (!areas.Empty)
	{
		CNavArea area = view_as<CNavArea>(areas.Pop());
		if (!area.GetCenter(center))
		{
			complete = false;
			continue;
		}

		float fromBomb = GetVectorDistance(center, danger);
		float route = float(area.CostSoFar) + firstLeg;
		if (fromBomb < g_fBombBlastRadius || route > 6000.0)
			continue;

		bool extraDistance = fromBomb >= g_fBombBlastRadius + 150.0;
		bool arrives = route / 210.0 <= timeLeft;
		if (!found || (arrives && !timely) || (arrives == timely
			&& (arrives && extraDistance != preferred ? extraDistance : route < distance)))
		{
			found = true;
			preferred = extraDistance;
			timely = arrives;
			distance = route;
			Array_Copy(center, target, 3);
		}
	}
	delete areas;
	return found ? BotNav_Reachable : (complete ? BotNav_Unreachable : BotNav_Retry);
}

bool IsSafeBombEscapeSegment(const float origin[3], const float target[3])
{
	float route[3], toBomb[3], nearest[3];
	MakeVectorFromPoints(origin, target, route);
	MakeVectorFromPoints(origin, g_fBombPos, toBomb);
	float lengthSquared = GetVectorDotProduct(route, route);
	float fraction = lengthSquared > 0.0 ? GetVectorDotProduct(toBomb, route) / lengthSquared : 0.0;
	if (fraction < 0.0)
		fraction = 0.0;
	if (fraction > 1.0)
		fraction = 1.0;
	for (int axis = 0; axis < 3; axis++)
		nearest[axis] = origin[axis] + route[axis] * fraction;
	return GetVectorDistance(nearest, g_fBombPos) >= g_fBombBlastRadius;
}

bool FindBombEscapeCover(const float origin[3], float cover[3])
{
	CNavArea area = NavMesh_GetNearestArea(origin, false, 50.0);
	if (area == INVALID_NAV_AREA)
		return false;

	ArrayStack spots = new ArrayStack();
	area.GetHidingSpots(spots);
	float shortest = 350.0, position[3];
	float from[3];
	Array_Copy(origin, from, 3);
	from[2] += 2.0;
	bool found = false;
	while (!spots.Empty)
	{
		HidingSpot spot = view_as<HidingSpot>(spots.Pop());
		if (!spot.HasGoodCover() || spot.IsExposed())
			continue;
		spot.GetPosition(position);
		float distance = GetVectorDistance(origin, position);
		if (distance >= shortest || !IsSafeBombEscapeSegment(origin, position))
			continue;

		float end[3], mins[3] = {-16.0, -16.0, 0.0}, maxs[3] = {16.0, 16.0, 54.0};
		Array_Copy(position, end, 3);
		end[2] += 2.0;
		TR_TraceHullFilter(from, end, mins, maxs, MASK_PLAYERSOLID, TraceEntityFilterStuff);
		if (!TR_DidHit())
		{
			shortest = distance;
			found = true;
			Array_Copy(position, cover, 3);
		}
	}
	delete spots;
	return found;
}

bool IsEvacuatingC4(int client)
{
	return g_bBombPlanted && C4MovementReady() && TCoordIdentityMatches(client, g_iPlantedBombRef)
		&& !g_TCoord[client].contesting && TReleasedFromGuard(client)
		&& (g_TCoord[client].escapeAllowed || GetTask(client) == ESCAPE_FROM_BOMB)
		&& g_fBombBlastRadius > 0.0 && GetVectorDistance(g_fBotOrigin[client], g_fBombPos) < g_fBombBlastRadius;
}

void UpdateBombEscape(int client, int bomb)
{
	if (!CanTEscape(client, bomb) || ShouldSaveInsteadOfRetake(client) || g_fBombBlastRadius <= 0.0)
		return;

	float origin[3], now = GetGameTime();
	GetClientAbsOrigin(client, origin);
	if (GetVectorDistance(origin, g_fBombPos) >= g_fBombBlastRadius)
	{
		if (!g_BombEscape[client].safe)
		{
			ClearC4Move(client);
			g_BombEscape[client].safe = true;
		}
		if (C4MovementInterrupted(client))
		{
			g_C4Move[client].sampled = false;
			return;
		}
		if (!g_BombEscape[client].foundCover)
		{
			g_BombEscape[client].foundCover = true;
			g_BombEscape[client].hasCover = FindBombEscapeCover(origin, g_BombEscape[client].cover);
		}
		if (g_BombEscape[client].hasCover && IsSafeBombEscapeSegment(origin, g_BombEscape[client].cover)
			&& GetVectorDistance(origin, g_BombEscape[client].cover) > 24.0)
		{
			if (UpdateC4Move(client, C4_Escape, g_iPlantedBombRef, g_BombEscape[client].cover,
				g_BombEscape[client].cover, BotNav_Reachable, GetVectorDistance(origin, g_BombEscape[client].cover), now))
				TraceTCoordMove(client, "escape_move", "safe_cover", g_C4Move[client].step);
		}
		else
			ClearC4Move(client);
		return;
	}

	if (g_BombEscape[client].safe)
	{
		g_BombEscape[client].safe = false;
		ClearC4Move(client);
	}
	if (!g_BombEscape[client].reachable)
		return;
	if (!g_BombEscape[client].active
		&& BotNavEndpointArea(origin, BotNav_BombEscape, true) != g_TCoord[client].escapeStartArea)
		return;

	if (UpdateC4Move(client, C4_Escape, g_iPlantedBombRef, g_BombEscape[client].target,
		g_BombEscape[client].target, BotNav_Reachable,
		g_BombEscape[client].active ? -1.0 : g_BombEscape[client].travelDistance, now))
	{
		g_BombEscape[client].active = true;
		TraceTCoordMove(client, "escape_move", "approved", g_C4Move[client].step);
	}
	else if (g_C4Move[client].stalled)
	{
		g_BombEscape[client].active = false;
		g_BombEscape[client].reachable = false;
		g_BombEscape[client].unreachable = true;
		g_BombEscape[client].travelDistance = 0.0;
		g_BombEscape[client].nextSearchAt = now + 1.0;
	}
}

void ApplyC4MovementInput(int client, int &buttons, float velocity[3])
{
	if (IsEvacuatingC4(client) && GetTask(client) != ESCAPE_FROM_FLAMES
		&& GetEntityMoveType(client) != MOVETYPE_LADDER)
		buttons &= ~IN_SPEED;

	if (HoldC4Station(client) || HoldSafeC4Escape(client))
	{
		buttons &= ~(IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP);
		velocity[0] = 0.0;
		velocity[1] = 0.0;
	}
}

bool HoldSafeC4Escape(int client)
{
	return g_C4MoveHook && g_BombEscape[client].safe && C4MovementReady()
		&& TCoordIdentityMatches(client, g_iPlantedBombRef) && g_TCoord[client].escapeAllowed
		&& !C4MovementInterrupted(client) && GetVectorDistance(g_fBotOrigin[client], g_fBombPos) >= g_fBombBlastRadius
		&& (!g_BombEscape[client].hasCover || g_C4Move[client].stalled
			|| GetVectorDistance(g_fBotOrigin[client], g_BombEscape[client].cover) <= 24.0);
}

void ConsumeBombEscapeRoute(int client)
{
	int bomb = GetActivePlantedBomb();
	if (bomb == -1 || g_BombEscape[client].active || !TCoordIdentityMatches(client, g_iPlantedBombRef))
		return;

	float origin[3];
	GetClientAbsOrigin(client, origin);
	BotNavStatus status;
	if (!ReadBotNavWork(client, BotNav_BombEscape, g_iPlantedBombRef, origin, g_fBombPos,
		g_BombEscape[client].target, g_BombEscape[client].travelDistance, status))
		return;

	CacheTEscapeRoute(client, status, origin, GetGameTime());
	if (status == BotNav_Reachable && CanTEscape(client, bomb))
		UpdateBombEscape(client, bomb);
}

bool HasDefuseCover(int defuser)
{
	float eyes[3];
	for (int client = 1; client <= MaxClients; client++)
	{
		if (client == defuser || !IsValidClient(client) || !IsPlayerAlive(client) || GetClientTeam(client) != CS_TEAM_CT)
			continue;
		GetClientEyePosition(client, eyes);
		if (GetVectorDistance(eyes, g_fBombPos) <= BOMB_GUARD_CLEAR_RADIUS && IsPointVisible(eyes, g_fBombPos))
			return true;
	}
	return false;
}

int UpdateBombTiming(int bomb, float now)
{
	float timeLeft = GetEntPropFloat(bomb, Prop_Send, "m_flC4Blow") - now;
	int defuser = GetActiveCTDefuser(bomb);
	bool defuseCanFinish = defuser != 0 && IsDefuseInTime(bomb);
	PlanTPostPlant(bomb, now, timeLeft, defuser);
	int preferredKit = 0;
	int incumbent = GetClientFromSerial(g_RetakeLead.kitSerial);
	bool incumbentUsable;
	bool kitRoutesReady = true;
	float bestETA;
	for (int client = 1; client <= MaxClients; client++)
	{
		if (!DR_IsClient(client))
			continue;
		if (GetClientTeam(client) == CS_TEAM_T)
		{
			if (timeLeft > 0.0)
			{
				UpdateBombEscape(client, bomb);
				ApplyTGuardMove(client);
			}
			continue;
		}

		g_RetakeYieldKitSerial[client] = 0;
		g_bRetakeMustRun[client] = false;
		g_bHoldDefuse[client] = false;
		float minimumDefuse = GetDefuseDuration(client);
		if (client == defuser)
		{
			g_bRetakeTooLate[client] = !defuseCanFinish;
			g_bHoldDefuse[client] = defuseCanFinish && (timeLeft <= minimumDefuse + 0.5 || HasDefuseCover(client));
			continue;
		}

		float distance, seconds;
		BotNavStatus status = GetBombTravelEstimate(client, distance, seconds);
		bool hasRoute = status == BotNav_Reachable;
		g_bRetakeTooLate[client] = !defuseCanFinish
			&& (hasRoute ? timeLeft < seconds + minimumDefuse + 0.5 : timeLeft < minimumDefuse);
		float walkWindow = 250.0 + 175.0 * float(g_iAliveCountT);
		if (walkWindow > 900.0)
			walkWindow = 900.0;
		g_bRetakeMustRun[client] = hasRoute && (g_iAliveCountT == 0 || distance >= walkWindow
			|| timeLeft <= seconds + minimumDefuse + 3.0 + distance * 0.0037);

		if (defuser == 0 && timeLeft > BOMB_RETAKE_YIELD_MIN_TIME && minimumDefuse == 5.0 && CanLeadRetake(client))
		{
			if (client == incumbent)
			{
				if (hasRoute)
				{
					g_RetakeLead.minTimeLeft = GetRetakeYieldMinTime(seconds);
					g_RetakeLeadSampleAt = now;
				}
				incumbentUsable = status != BotNav_Unreachable && now - g_RetakeLeadSampleAt <= 1.0
					&& timeLeft > g_RetakeLead.minTimeLeft;
			}
			if (status == BotNav_Pending)
				kitRoutesReady = false;
			else if (hasRoute && GetRetakeYieldMinTime(seconds) < timeLeft && (!preferredKit || seconds < bestETA
				|| (seconds == bestETA && client == incumbent)))
			{
				preferredKit = client;
				bestETA = seconds;
			}
		}
	}
	if (!kitRoutesReady && incumbentUsable)
		return incumbent;
	if (!kitRoutesReady || preferredKit == 0)
	{
		g_RetakeLead.kitSerial = 0;
		return 0;
	}

	g_RetakeLead.kitSerial = GetClientSerial(preferredKit);
	g_RetakeLead.minTimeLeft = GetRetakeYieldMinTime(bestETA);
	g_RetakeLeadSampleAt = now;
	return preferredKit;
}

bool HasRetakeCoverDuty(int client, int bomb, int defuser)
{
	return client != defuser && ((defuser != 0 && IsDefuseInTime(bomb)) || ShouldYieldToRetakeKit(client, bomb));
}

bool GetRetakeCoverPosition(const float origin[3], float cover[3])
{
	float away[3];
	MakeVectorFromPoints(g_fBombPos, origin, away);
	away[2] = 0.0;
	if (GetVectorLength(away) < 1.0)
		return false;

	NormalizeVector(away, away);
	cover[0] = g_fBombPos[0] + away[0] * 350.0;
	cover[1] = g_fBombPos[1] + away[1] * 350.0;
	cover[2] = g_fBombPos[2];
	return true;
}

BotNavStatus MoveToRetakeCover(int client, const float origin[3])
{
	float cover[3], target[3], distance;
	if (C4MoveIdentityMatches(client, g_iPlantedBombRef) && g_C4Move[client].kind == C4_Cover)
		Array_Copy(g_C4Move[client].goal, cover, 3);
	else if (BotNavContextMatches(client, g_BotNavWork[client][BotNav_RetakeCover])
		&& g_BotNavWork[client][BotNav_RetakeCover].targetRef == g_iPlantedBombRef)
		Array_Copy(g_BotNavWork[client][BotNav_RetakeCover].destination, cover, 3);
	else if (!GetRetakeCoverPosition(origin, cover))
		return BotNav_Unreachable;
	BotNavStatus status = RequestBotNavWork(client, BotNav_RetakeCover, g_iPlantedBombRef, origin, cover, target, distance);
	if (status == BotNav_Reachable || g_C4Move[client].kind == C4_Cover)
		UpdateC4Move(client, C4_Cover, g_iPlantedBombRef, cover, cover, status, distance, GetGameTime());
	return g_C4Move[client].stalled ? BotNav_Unreachable : status;
}

bool C4BlocksAutoTask(int client)
{
	return C4MovementReady() && C4MoveIdentityMatches(client, g_C4Move[client].ref)
		&& !g_C4Move[client].stalled && C4MoveTargetCurrent(client);
}

void PlanCTRetake(int client, int bomb, int preferredKit, int defuser, float now)
{
	if (!C4MovementReady() || !DR_IsClient(client) || GetClientTeam(client) != CS_TEAM_CT)
		return;

	bool defuseInTime = defuser != 0 && IsDefuseInTime(bomb);
	bool yielding = client != preferredKit && ShouldYieldToRetakeKit(client, bomb);
	if (client == defuser || (g_bRetakeTooLate[client] && !yielding) || ShouldSaveInsteadOfRetake(client))
	{
		ClearC4Move(client);
		return;
	}
	if (C4MovementInterrupted(client) || DR_IsReserved(client))
	{
		g_C4Move[client].sampled = false;
		return;
	}

	float origin[3], target[3], distance, seconds;
	GetClientAbsOrigin(client, origin);
	if (yielding || defuseInTime)
	{
		BotNavStatus cover = MoveToRetakeCover(client, origin);
		if (cover == BotNav_Reachable || (cover == BotNav_Pending && g_C4Move[client].kind == C4_Cover))
			return;
	}
	else
		CancelBotNavWork(client, BotNav_RetakeCover);

	if (GetVectorDistance(origin, g_fBombPos) <= 45.0)
	{
		ClearC4Move(client);
		return;
	}

	BotNavStatus status = GetBombTravelEstimate(client, distance, seconds);
	if (status == BotNav_Unreachable || (!defuseInTime && !yielding
		&& status == BotNav_Reachable && GetEntPropFloat(bomb, Prop_Send, "m_flC4Blow") - now
			< seconds + GetDefuseDuration(client) + 0.5))
	{
		ClearC4Move(client);
		return;
	}
	if (status == BotNav_Pending && !C4MoveIdentityMatches(client, g_iPlantedBombRef))
		return;

	Array_Copy(g_fBombPos, target, 3);
	UpdateC4Move(client, C4_Retake, g_iPlantedBombRef, target, target, status, distance, now);
	if (C4BlocksAutoTask(client))
	{
		ResetWeaponPickup(client);
		DR_YieldApproachingGrenadeToC4(client);
	}
}

public Action Timer_MoveToBomb(Handle hTimer, any data)
{
	UpdateTCoordinationPause();
	if (!g_bBombPlanted)
	{
		float now = GetGameTime();
		if (g_cvTCoordDebug.BoolValue && g_TApproach.planting && now >= g_TApproach.nextAt && TCoordRoundReady())
			g_TApproach.coverCycles++;
		UpdateLooseBombRescue(now);
		PlanLooseC4Guards(now);
		UpdateTApproach(now);
		return Plugin_Continue;
	}

	if (DR_FormalRound() && g_bFreezetimeEnd)
	{
		if (DR_Paused())
		{
			g_fNextBombPlanAt = 0.0;
			return Plugin_Continue;
		}
		float now = GetGameTime();
		if (now < g_fNextBombPlanAt)
			return Plugin_Continue;
		g_fNextBombPlanAt = now + 0.25;
		int bomb = GetActivePlantedBomb();
		if (bomb == -1)
			return Plugin_Continue;
		if (g_fBombBlastRadius <= 0.0)
			g_fBombBlastRadius = GetMapBombBlastRadius();
		int preferredKit = UpdateBombTiming(bomb, now);
		int defuser = GetActiveCTDefuser(bomb);
		for (int client = 1; client <= MaxClients; client++)
		{
			if (!DR_IsClient(client) || GetClientTeam(client) != CS_TEAM_CT)
				continue;
			if (preferredKit != 0 && client != preferredKit && GetDefuseDuration(client) == 10.0
				&& !IsCTCommittedToSave(client))
				g_RetakeYieldKitSerial[client] = g_RetakeLead.kitSerial;
			PlanCTRetake(client, bomb, preferredKit, defuser, now);
		}
		return Plugin_Continue;
	}

	float fC4Pos[3];
	Array_Copy(g_fBombPos, fC4Pos, 3);

	bool bLastManStanding = (g_iAliveCountT == 0 && g_iAliveCountCT == 1);

	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsFakeClient(i) || !IsPlayerAlive(i) || GetClientTeam(i) != CS_TEAM_CT)
			continue;

		if (!bLastManStanding && (g_bDontSwitch[i] || GetEntData(i, g_iBotNearbyEnemiesOffset) != 0))
			continue;

		float origin[3];
		GetClientAbsOrigin(i, origin);
		float fDistanceToBomb = GetVectorDistance(origin, fC4Pos);

		if (GetTask(i) == ESCAPE_FROM_BOMB || GetTask(i) == ESCAPE_FROM_FLAMES)
			continue;

		if (ShouldSaveInsteadOfRetake(i))
			continue;

		int iGuardThreat;
		float fGuardThreatPos[3];
		float fGuardC4Pos[3];
		if (GetBombGuardThreat(i, iGuardThreat, fGuardThreatPos, fGuardC4Pos))
		{
			ClearBombGuardThreat(i, iGuardThreat, fGuardThreatPos);
			continue;
		}

		bool bShouldMoveToBomb = (bLastManStanding && fDistanceToBomb > 30.0) || fDistanceToBomb > 2000.0;
		if (bShouldMoveToBomb && ThrottleBombMove(i, fC4Pos))
		{
			if (!IsBotPlantingOrDefusing(i) )
				SwitchWeapon(i, GetPlayerWeaponSlot(i, CS_SLOT_KNIFE));
			BotMoveTo(i, fC4Pos, FASTEST_ROUTE);
		}
	}

	return Plugin_Continue;
}

bool IsTeamEcoRound(int team)
{
    int averageMoney = team == CS_TEAM_T ? g_iAvgMoneyT : g_iAvgMoneyCT;
    return !IsResetRound() && !IsTeamForcing(team) && averageMoney < 3000;
}

int GetDropReceiver(int donor)
{
    if (g_DropOrder[donor].receiverSerial == 0 || g_DropOrder[donor].round != g_DRRoundSerial
        || !IsValidClient(donor) || !IsPlayerAlive(donor) || GetClientSerial(donor) != g_DropOrder[donor].donorSerial
        || GetClientTeam(donor) != g_DropOrder[donor].team)
        return 0;

    int receiver = GetClientFromSerial(g_DropOrder[donor].receiverSerial);
    if (!IsValidClient(receiver) || !IsPlayerAlive(receiver) || GetClientTeam(receiver) != g_DropOrder[donor].team)
        return 0;
    return receiver;
}

int GetClaimedDrop(int client, const DropClaim claim)
{
    if (claim.weaponRef == 0 || claim.round != g_DRRoundSerial || !IsValidClient(client)
        || !IsPlayerAlive(client) || GetClientSerial(client) != claim.serial || GetClientTeam(client) != claim.team)
        return -1;

    int weapon = EntRefToEntIndex(claim.weaponRef);
    return IsValidEntity(weapon) ? weapon : -1;
}

void BindDropClaim(DropClaim claim, int client, int weapon)
{
    claim.weaponRef = EntIndexToEntRef(weapon);
    claim.serial = GetClientSerial(client);
    claim.team = GetClientTeam(client);
    claim.round = g_DRRoundSerial;
}

bool HasIncomingDrop(int client)
{
    int weapon = GetClaimedDrop(client, g_DropDelivery[client]);
    if (weapon != -1)
    {
        int owner = GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity");
        if (owner == -1 || owner == client)
            return true;
    }
    for (int donor = 1; donor <= MaxClients; donor++)
        if (g_DropOrder[donor].receiverSerial != 0 && GetDropReceiver(donor) == client)
            return true;
    return false;
}

int DropReservationOwner(int weapon)
{
    if (GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != -1)
        return 0;

    int ref = EntIndexToEntRef(weapon);
    for (int client = 1; client <= MaxClients; client++)
    {
        if (g_DropRecovery[client].weaponRef == ref && GetClaimedDrop(client, g_DropRecovery[client]) == weapon
            && (!g_bFreezetimeEnd || GetGameTime() - g_fFreezeTimeEnd < DROP_RECOVERY_TIME))
            return client;
        if (g_DropDelivery[client].weaponRef == ref && GetClaimedDrop(client, g_DropDelivery[client]) == weapon
            && !IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY)))
            return client;
    }
    return 0;
}

void ClearIncomingDrop(int client)
{
    g_DropDelivery[client].weaponRef = 0;
    if (!IsClientConnected(client))
        return;

    int serial = GetClientSerial(client);
    for (int donor = 1; donor <= MaxClients; donor++)
        if (g_DropOrder[donor].receiverSerial == serial)
            g_DropOrder[donor].receiverSerial = 0;
}

void ClearDropClient(int client)
{
    ClearIncomingDrop(client);
    g_DropOrder[client].receiverSerial = 0;
    g_DropRecovery[client].weaponRef = 0;
    g_iPurchasedDropRef[client] = 0;
    g_bDropWaitForNeutral[client] = false;
    g_bBuyingCheapDrop[client] = false;
    g_bHasGottenDrop[client] = false;
}

void ResetRoundDrops()
{
    for (int client = 1; client <= MaxClients; client++)
    {
        g_DropOrder[client].receiverSerial = 0;
        g_DropDelivery[client].weaponRef = 0;
        g_DropRecovery[client].weaponRef = 0;
        g_iPurchasedDropRef[client] = 0;
        g_bDropWaitForNeutral[client] = false;
        g_bBuyingCheapDrop[client] = false;
        g_bHasGottenDrop[client] = false;
    }
}

void ConfirmDropReceipt(int client)
{
    if (!IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY)))
        return;
    g_bHasGottenDrop[client] = true;
    ClearIncomingDrop(client);
}

public void OnDropItemPickup(Event event, const char[] name, bool dontBroadcast)
{
    int client = GetClientOfUserId(event.GetInt("userid"));
    if (!IsValidClient(client) || !IsPlayerAlive(client))
        return;

    int weapon = GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY);
    if (!IsValidEntity(weapon))
        return;
    if (HasIncomingDrop(client))
        ConfirmDropReceipt(client);

    int ref = EntIndexToEntRef(weapon);
    for (int claimant = 1; claimant <= MaxClients; claimant++)
    {
        if (g_DropDelivery[claimant].weaponRef == ref)
            g_DropDelivery[claimant].weaponRef = 0;
        if (g_DropRecovery[claimant].weaponRef == ref)
        {
            g_DropRecovery[claimant].weaponRef = 0;
            if (g_DropOrder[claimant].receiverSerial == 0)
                g_iPurchasedDropRef[claimant] = 0;
        }
    }
}

public int BombTravelPathCost(CNavArea area, CNavArea from, CNavLadder ladder, any data)
{
    if (from == INVALID_NAV_AREA)
        return 0;
    if (ladder != INVALID_NAV_LADDER)
        return from.CostSoFar + RoundToCeil(ladder.Length);

    float start[3], end[3];
    if (!from.GetCenter(start) || !area.GetCenter(end))
        return -1;
    return from.CostSoFar + RoundToCeil(GetVectorDistance(start, end));
}

bool GetNavTravelDistance(const float origin[3], const float destination[3], CNavArea start, CNavArea goal, float &distance)
{
    if (start == INVALID_NAV_AREA || goal == INVALID_NAV_AREA)
        return false;

    if (start == goal)
    {
        distance = GetVectorDistance(origin, destination);
        return true;
    }

    float startCenter[3], goalCenter[3];
    if (!start.GetCenter(startCenter) || !goal.GetCenter(goalCenter)
        || !NavMesh_BuildPath(start, goal, destination, BombTravelPathCost))
        return false;

    distance = float(goal.CostSoFar) + GetVectorDistance(origin, startCenter) + GetVectorDistance(goalCenter, destination);
    return true;
}

void ResetBotNavTopology()
{
	g_RetakeLead.kitSerial = 0;
	ClearLooseC4Guards();
	InvalidateBotNavWork();
	InvalidateTCoordinationRoutes();
	for (int client = 1; client <= MaxClients; client++)
	{
		g_BombEscape[client].nextSearchAt = 0.0;
		g_BombEscape[client].reachable = false;
		g_BombEscape[client].unreachable = false;
		g_BombEscape[client].active = false;
		g_BombEscape[client].foundCover = false;
		g_BombEscape[client].hasCover = false;
		g_BombEscape[client].safe = false;
		g_RetakeYieldKitSerial[client] = 0;
		g_bRetakeMustRun[client] = false;
		g_bSaveTargetValid[client] = false;
		g_bSaveSettled[client] = false;
		ClearC4Move(client);
	}
}

public void OnNavMeshLoaded(bool success)
{
	if (success)
		ResetBotNavTopology();
}

public void OnBotNavBlocked(Event event, const char[] name, bool dontBroadcast)
{
	ResetBotNavTopology();
}

bool ResolveBotNavDestination(int client, BotNavPurpose purpose, int targetRef, float destination[3])
{
	int target = targetRef == 0 ? -1 : EntRefToEntIndex(targetRef);
	switch (purpose)
	{
		case BotNav_BombTravel, BotNav_BombEscape, BotNav_RetakeCover:
		{
			if (!g_bFreezetimeEnd || !DR_FormalRound() || target == -1 || GetActivePlantedBomb() != target)
				return false;
			int defuser = GetActiveCTDefuser(target);
			if (purpose == BotNav_BombEscape && (!TCoordIdentityMatches(client, targetRef)
				|| !CanPlanBombMovement(client) || ShouldSaveInsteadOfRetake(client)))
				return false;
			if (purpose == BotNav_RetakeCover)
			{
				int enemy;
				float threat[3];
				return !C4MovementInterrupted(client) && !ShouldSaveInsteadOfRetake(client)
					&& HasRetakeCoverDuty(client, target, defuser)
					&& !HasActionableGuardThreat(client, enemy, threat);
			}
			if (purpose == BotNav_BombTravel && client == defuser)
				return false;
			Array_Copy(g_fBombPos, destination, 3);
			return true;
		}
		case BotNav_TObjective, BotNav_TGuardSpot:
		{
			if (!TCoordRoundReady() || GetClientTeam(client) != CS_TEAM_T || !IsValidEntity(target))
				return false;
			if (g_bBombPlanted)
			{
				if (GetActivePlantedBomb() != target)
					return false;
				if (purpose == BotNav_TObjective)
					Array_Copy(g_fBombPos, destination, 3);
				return true;
			}
			char classname[32];
			GetEntityClassname(target, classname, sizeof(classname));
			return StrEqual(classname, "func_bomb_target");
		}
		case BotNav_CTLooseGuard:
		{
			return LooseGuardRequestCurrent(client, targetRef);
		}
		case BotNav_LooseBomb:
		{
			if (!g_bFreezetimeEnd || g_bBombPlanted || !DR_FormalRound() || GetRoundTimeLeft() >= 45.0
				|| !IsLooseBombOnGround(target) || !CanRescueLooseBomb(client))
				return false;
			GetEntPropVector(target, Prop_Send, "m_vecOrigin", destination);
			return true;
		}
		case BotNav_C4Progress:
		{
			return C4MovementReady() && C4MoveIdentityMatches(client, targetRef)
				&& C4MoveTargetCurrent(client)
				&& GetVectorDistance(g_C4Move[client].goal, destination, true) <= 0.01;
		}
		case BotNav_Save:
		{
			return (targetRef == 0 || (target != -1 && GetActivePlantedBomb() == target))
				&& !g_bSaveSettled[client] && !IsSavingBotUnderDirectThreat(client)
				&& ShouldSaveInsteadOfRetake(client) && GetSaveDangerPosition(client, destination);
		}
		case BotNav_DropPickup, BotNav_WeaponPickup:
		{
			if (!g_bFreezetimeEnd || !CanPursueWeaponPickup(client) || !GetUnownedWeaponPosition(target, destination))
				return false;
			int owner = DropReservationOwner(target);
			if (purpose == BotNav_DropPickup)
				return owner == client && !DR_VisibleEnemy(client) && !ShouldSaveInsteadOfRetake(client);
			return owner == 0 && !IsBotMimicBlockedPhase() && g_bIsProBot[client]
				&& CanScanWeaponPickup(client) && !ShouldSaveInsteadOfRetake(client);
		}
	}
	return false;
}

void TryCollectReservedDrop(int client, int weapon, int temporaryRef = 0)
{
    if (!IsFakeClient(client) || !CanPursueWeaponPickup(client) || DR_VisibleEnemy(client)
        || ShouldSaveInsteadOfRetake(client))
        return;

    int primary = GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY);
    if (IsValidEntity(primary) && EntIndexToEntRef(primary) != temporaryRef)
        return;

    float origin[3], eyes[3], position[3];
    GetClientAbsOrigin(client, origin);
    GetClientEyePosition(client, eyes);
    if (!GetUnownedWeaponPosition(weapon, position) || DropReservationOwner(weapon) != client)
        return;
    int ref = EntIndexToEntRef(weapon);
    if (GetVectorDistance(origin, position) <= 72.0 && IsDroppedWeaponAccessible(eyes, position))
    {
        if (IsValidEntity(primary))
        {
            CS_DropWeapon(client, primary, false);
            weapon = EntRefToEntIndex(ref);
            if (IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY))
                || !GetUnownedWeaponPosition(weapon, position) || DropReservationOwner(weapon) != client)
                return;
        }
        EquipPlayerWeapon(client, weapon);
        if (GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY) == weapon)
            SwitchWeapon(client, weapon);
    }
    else if (g_bFreezetimeEnd)
    {
        float target[3], distance;
        if (RequestBotNavWork(client, BotNav_DropPickup, ref, origin, position, target, distance) == BotNav_Reachable)
            BotMoveTo(client, position, FASTEST_ROUTE);
    }
}

void CollectGroundWeaponCandidates(ArrayList candidates)
{
    GroundWeaponCandidate candidate;
    int weapon = -1;
    while ((weapon = FindEntityByClassname(weapon, "weapon_*")) != -1)
    {
        candidate.entRef = EntIndexToEntRef(weapon);
        if (GetEntityClassname(weapon, candidate.classname, sizeof(candidate.classname)))
            candidates.PushArray(candidate);
    }
}

ArrayList GetGroundWeaponCandidates()
{
    int tick = GetGameTickCount();
    if (g_GroundWeaponCandidates == null)
        g_GroundWeaponCandidates = new ArrayList(sizeof(GroundWeaponCandidate));
    if (g_GroundWeaponCandidateTick != tick)
    {
        g_GroundWeaponCandidates.Clear();
        CollectGroundWeaponCandidates(g_GroundWeaponCandidates);
        g_GroundWeaponCandidateTick = tick;
    }
    return g_GroundWeaponCandidates;
}

int FindNearbyDropForReceiver(int client, bool fresh = false)
{
    ArrayList candidates = fresh ? new ArrayList(sizeof(GroundWeaponCandidate)) : GetGroundWeaponCandidates();
    if (fresh)
        CollectGroundWeaponCandidates(candidates);

    float origin[3], eyes[3], position[3];
    GetClientAbsOrigin(client, origin);
    GetClientEyePosition(client, eyes);

    GroundWeaponCandidate candidate;
    int closest = -1;
    float closestDistance = 72.0 * 72.0;
    for (int i = 0; i < candidates.Length; i++)
    {
        candidates.GetArray(i, candidate);
        int weapon = EntRefToEntIndex(candidate.entRef);
        if (!GetUnownedWeaponPosition(weapon, position) || !HasEntProp(weapon, Prop_Send, "m_iItemDefinitionIndex")
            || eItems_GetWeaponSlotByDefIndex(GetEntProp(weapon, Prop_Send, "m_iItemDefinitionIndex")) != CS_SLOT_PRIMARY)
            continue;

        float distance = GetVectorDistance(origin, position, true);
        if (distance <= closestDistance && IsDroppedWeaponAccessible(eyes, position) && DropReservationOwner(weapon) == 0)
        {
            closestDistance = distance;
            closest = weapon;
        }
    }
    if (fresh)
        delete candidates;
    return closest;
}

void ProcessReservedDropDelivery(int client, bool paused)
{
    if (g_DropDelivery[client].weaponRef == 0) return;

    int weapon = GetClaimedDrop(client, g_DropDelivery[client]);
    if (weapon != -1 && IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY)))
        ConfirmDropReceipt(client);
    else if (weapon == -1 || GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != -1)
        g_DropDelivery[client].weaponRef = 0;
    else if (!paused)
    {
        TryCollectReservedDrop(client, weapon);
        ConfirmDropReceipt(client);
    }
}

void ProcessReservedDropRecovery(int client, bool paused)
{
    if (g_DropRecovery[client].weaponRef == 0 || g_DropOrder[client].receiverSerial != 0)
        return;

    int original = GetClaimedDrop(client, g_DropRecovery[client]);
    if (original == -1 || GetEntPropEnt(original, Prop_Send, "m_hOwnerEntity") != -1
        || (g_bFreezetimeEnd && GetGameTime() - g_fFreezeTimeEnd >= DROP_RECOVERY_TIME))
    {
        g_DropRecovery[client].weaponRef = 0;
        g_iPurchasedDropRef[client] = 0;
    }
    else if (!paused)
    {
        TryCollectReservedDrop(client, original, g_iPurchasedDropRef[client]);
    }
}

void ConsumeReservedDropRoute(int client, int targetRef)
{
    if (g_DropDelivery[client].weaponRef == targetRef)
        ProcessReservedDropDelivery(client, false);
    else if (g_DropRecovery[client].weaponRef == targetRef)
        ProcessReservedDropRecovery(client, false);
}

bool ProcessDropClaims(bool paused)
{
    bool pending = false;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (g_DropOrder[client].receiverSerial != 0)
        {
            int receiver = GetDropReceiver(client);
            if (!receiver)
                g_DropOrder[client].receiverSerial = 0;
            else if (IsValidEntity(GetPlayerWeaponSlot(receiver, CS_SLOT_PRIMARY)))
                ConfirmDropReceipt(receiver);
            else if (g_bFreezetimeEnd)
                g_DropOrder[client].receiverSerial = 0;
        }

        ProcessReservedDropDelivery(client, paused);
        ProcessReservedDropRecovery(client, paused);
        pending = pending || g_DropDelivery[client].weaponRef != 0 || g_DropRecovery[client].weaponRef != 0;
    }
    return pending;
}

bool IsDropDonorAvailable(int client)
{
    if (!IsValidClient(client) || !IsFakeClient(client) || !IsPlayerAlive(client)
        || g_DropOrder[client].receiverSerial != 0 || g_DropRecovery[client].weaponRef != 0
        || !GetEntProp(client, Prop_Send, "m_bInBuyZone"))
        return false;
    g_iPurchasedDropRef[client] = 0;
    if (g_bDropWaitForNeutral[client])
    {
        if (view_as<LookAtSpotState>(GetEntData(client, g_iBotLookAtSpotStateOffset)) != NOT_LOOKING_AT_SPOT)
            return false;
        g_bDropWaitForNeutral[client] = false;
    }
    return true;
}

public Action Timer_DropWeapons(Handle hTimer, any data)
{
    if (GetGameTime() - g_fRoundStart <= 3.0)
        return Plugin_Continue;

    bool paused = DR_Paused();
    bool pending = ProcessDropClaims(paused);
    if (g_bFreezetimeEnd)
    {
        if (pending)
            return Plugin_Continue;
        g_hDropWeaponsTimer = null;
        return Plugin_Stop;
    }
    if (paused)
        return Plugin_Continue;

    ArrayList aBotsT = new ArrayList(3);
    ArrayList aBotsCT = new ArrayList(3);
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsDropDonorAvailable(client))
            continue;

        int team = GetClientTeam(client);
        if ((team != CS_TEAM_T && team != CS_TEAM_CT) || IsTeamEcoRound(team))
            continue;
        int primary = GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY);
        if (!IsValidEntity(primary))
            continue;

        CSWeaponID purchase = CS_ItemDefIndexToID(GetEntProp(primary, Prop_Send, "m_iItemDefinitionIndex"));
        int money = GetEntProp(client, Prop_Send, "m_iAccount");
        if (purchase == CSWeapon_NONE || money < CS_GetWeaponPrice(client, purchase))
            continue;

        GetEntityClassname(primary, g_szPreviousBuy[client], sizeof(g_szPreviousBuy[]));
        ReplaceString(g_szPreviousBuy[client], sizeof(g_szPreviousBuy[]), "weapon_", "");
        int entry[3];
        entry[0] = client;
        entry[1] = money;
        entry[2] = view_as<int>(purchase);
        ArrayList donors = team == CS_TEAM_T ? aBotsT : aBotsCT;
        donors.PushArray(entry);
    }

    SortADTArrayCustom(aBotsT, Sort_BotMoneyDesc);
    SortADTArrayCustom(aBotsCT, Sort_BotMoneyDesc);
    bool bNeedDropT, bNeedDropCT;
    AssignDrops(aBotsT, aBotsCT, bNeedDropT, bNeedDropCT, false);

    if (bNeedDropT)
        CollectCheapDroppers(aBotsT, CS_TEAM_T);
    else
        aBotsT.Clear();
    if (bNeedDropCT)
        CollectCheapDroppers(aBotsCT, CS_TEAM_CT);
    else
        aBotsCT.Clear();
    if (aBotsT.Length > 0 || aBotsCT.Length > 0)
        AssignDrops(aBotsT, aBotsCT, bNeedDropT, bNeedDropCT, true);

    delete aBotsT;
    delete aBotsCT;
    return Plugin_Continue;
}

void AssignDrops(ArrayList aBotsT, ArrayList aBotsCT, bool &bNeedDropT, bool &bNeedDropCT, bool cheap)
{
    bNeedDropT = false;
    bNeedDropCT = false;
    for (int iClient = 1; iClient <= MaxClients; iClient++)
    {
        if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || g_bHasGottenDrop[iClient] || HasIncomingDrop(iClient)
            || g_DropRecovery[iClient].weaponRef != 0 || !GetEntProp(iClient, Prop_Send, "m_bInBuyZone"))
            continue;

        int team = GetClientTeam(iClient);
        if ((team != CS_TEAM_T && team != CS_TEAM_CT) || IsValidEntity(GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY))
            || GetEntProp(iClient, Prop_Send, "m_iAccount") >= 3000)
            continue;

        if (!cheap)
        {
            int floorWeapon = FindNearbyDropForReceiver(iClient);
            if (floorWeapon != -1)
            {
                BindDropClaim(g_DropDelivery[iClient], iClient, floorWeapon);
                TryCollectReservedDrop(iClient, floorWeapon);
                ConfirmDropReceipt(iClient);
                continue;
            }
        }
        ArrayList aTeamBots = team == CS_TEAM_T ? aBotsT : aBotsCT;
        if (!aTeamBots.Length)
        {
            if (team == CS_TEAM_T)
                bNeedDropT = true;
            else
                bNeedDropCT = true;
            continue;
        }

        int entry[3];
        aTeamBots.GetArray(0, entry);
        aTeamBots.Erase(0);
        int donor = entry[0];
        int primary = GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY);
        if (!IsValidEntity(primary))
            continue;

        g_DropOrder[donor].round = g_DRRoundSerial;
        g_DropOrder[donor].donorSerial = GetClientSerial(donor);
        g_DropOrder[donor].receiverSerial = GetClientSerial(iClient);
        g_DropOrder[donor].team = team;
        g_DropOrder[donor].primaryRef = EntIndexToEntRef(primary);
        g_DropOrder[donor].purchase = view_as<CSWeaponID>(entry[2]);
        g_DropOrder[donor].cheap = cheap;

        float eyes[3];
        GetClientEyePosition(iClient, eyes);
        BotSetLookAt(donor, "Use entity", eyes, PRIORITY_HIGH, 3.0, false, 5.0, false);
        g_bDropWaitForNeutral[donor] = true;
    }
}

void CollectCheapDroppers(ArrayList aTeamBots, int iTeam)
{
    aTeamBots.Clear();
    CSWeaponID rifle = iTeam == CS_TEAM_T ? CSWeapon_GALILAR : CSWeapon_FAMAS;
    CSWeaponID smg = iTeam == CS_TEAM_T ? CSWeapon_MAC10 : CSWeapon_MP9;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (!IsDropDonorAvailable(client) || GetClientTeam(client) != iTeam
            || !IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY)))
            continue;

        int money = GetEntProp(client, Prop_Send, "m_iAccount");
        CSWeaponID purchase;
        if (money >= CS_GetWeaponPrice(client, rifle))
            purchase = rifle;
        else if (money >= CS_GetWeaponPrice(client, smg))
            purchase = smg;
        else
            continue;

        CS_WeaponIDToAlias(purchase, g_szPreviousBuy[client], sizeof(g_szPreviousBuy[]));
        int entry[3];
        entry[0] = client;
        entry[1] = money;
        entry[2] = view_as<int>(purchase);
        aTeamBots.PushArray(entry);
    }
    SortADTArrayCustom(aTeamBots, Sort_BotMoneyDesc);
}

public void OnPluginEnd()
{
	delete g_TGuardFirePoints;
	delete g_GroundWeaponCandidates;
	for (int client = 1; client <= MaxClients; client++)
		ResetWeaponPickup(client);
    DR_OnRoundEnd();
    delete g_hGetPlayerMaxSpeedCall;
    delete g_hReevaluateNativeTaskCall;
    DR_ReleaseOpeningIndex();
    delete g_DRCatalog;
    delete g_DRFiles;
    delete g_DRUnavailableFiles;
    delete g_DRPreparationRechecks;
    delete g_DREffects;
    for (int team = CS_TEAM_T; team <= CS_TEAM_CT; team++)
    {
        delete g_DRUsedGrenadePaths[team];
        delete g_DRActionIndex[team];
        for (int kind = 0; kind < 4; kind++)
            delete g_DRGrenadeIndex[team][kind];
    }
	ResetAllBotReactions("plugin_end");
}

public void OnClientPutInServer(int iClient)
{
    g_TSiteTouches[iClient] = 0;
    ResetClientBombTiming(iClient);
    ResetTCoordination(iClient);
    DR_ResetClient(iClient);
	ResetBotReaction(iClient, "put_in_server");
	if (!IsValidClient(iClient))
		return;

	InitializeClientProfileData(iClient);
	CreateTimer(0.2, Timer_RefreshPlayerResourceData, GetClientUserId(iClient));
}

public void OnClientPostAdminCheck(int iClient)
{
	InitializeClientProfileData(iClient);
	CreateTimer(0.2, Timer_RefreshPlayerResourceData, GetClientUserId(iClient));
}

void InitializeClientProfileData(int iClient)
{
    SetProfileRank(iClient, PROFILE_RANK_MIN);

    if (!IsFakeClient(iClient))
        return;

    g_bIsProBot[iClient] = IsBotInDatabase(iClient);

    if (g_bIsProBot[iClient])
    {
        GetBotCrosshairCode(iClient, g_szCrosshairCode[iClient], sizeof(g_szCrosshairCode[]));

        char szBotName[MAX_NAME_LENGTH];
        GetClientName(iClient, szBotName, sizeof(szBotName));

        if (IsTopBot(szBotName))
        {
            g_fLookAngleMaxAccel[iClient] = 100000.0;
            g_fReactionTime[iClient] = 0.0;
            g_fAggression[iClient] = 1.0;
        }
        else
        {
            g_fLookAngleMaxAccel[iClient] = Math_GetRandomFloat(4000.0, 7000.0);
            g_fReactionTime[iClient] = Math_GetRandomFloat(0.165, 0.325);
            g_fAggression[iClient] = Math_GetRandomFloat(0.0, 1.0);
        }
    }

    g_bUseUSP[iClient] = IsItMyChance(75.0);
    g_bUseM4A1S[iClient] = IsItMyChance(50.0);
    g_bUseCZ75[iClient] = IsItMyChance(20.0);
    g_pCurrArea[iClient] = INVALID_NAV_AREA;
}

void SetProfileRank(int iClient, int iRank)
{
	if (g_iProfileRank[iClient] == iRank)
		return;

	g_iProfileRank[iClient] = iRank;
	g_bProfileRanksDirty = true;
}

int GetProfileRankMaxPoints()
{
	ConVar hMaxRankPoints = FindConVar("ranks_matchmaking_point_ge");
	if (hMaxRankPoints == null || hMaxRankPoints.IntValue <= PROFILE_RANK_BASE_POINTS)
		return PROFILE_RANK_DEFAULT_MAX_POINTS;

	return hMaxRankPoints.IntValue;
}

int GetProfileRankFromRankMePoints(int iPoints)
{
	if (iPoints <= PROFILE_RANK_BASE_POINTS)
		return PROFILE_RANK_MIN;

	int iMaxPoints = GetProfileRankMaxPoints();
	if (iPoints >= iMaxPoints)
		return PROFILE_RANK_MAX;

	int iSteps = PROFILE_RANK_MAX - PROFILE_RANK_MIN;
	int iRange = iMaxPoints - PROFILE_RANK_BASE_POINTS;
	int iOffset = iPoints - PROFILE_RANK_BASE_POINTS;
	int iStepWidth = iRange / iSteps;
	int iRemainder = iRange % iSteps;
	int iLowerStep = 0;
	int iUpperStep = iSteps;
	while (iUpperStep - iLowerStep > 1)
	{
		int iStep = (iLowerStep + iUpperStep) / 2;
		int iThreshold = iStep * iStepWidth + (iStep * iRemainder + iSteps - 1) / iSteps;
		if (iOffset < iThreshold)
			iUpperStep = iStep;
		else
			iLowerStep = iStep;
	}

	return PROFILE_RANK_MIN + iLowerStep;
}

void RefreshProfileRankFromRankMe(int iClient)
{
	if (!IsValidClient(iClient) || !LibraryExists("rankme"))
		return;

	SetProfileRank(iClient, GetProfileRankFromRankMePoints(RankMe_GetPoints(iClient)));
}

public Action RankMe_OnPlayerLoaded(int iClient)
{
	RefreshProfileRankFromRankMe(iClient);
	return Plugin_Continue;
}

public Action OnMatchWinPanel(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	RequestFrame(Frame_RefreshProfileRanksFromRankMe);
	return Plugin_Continue;
}

void Frame_RefreshProfileRanksFromRankMe(any iData)
{
	for (int iClient = 1; iClient <= MaxClients; iClient++)
		RefreshProfileRankFromRankMe(iClient);
}

public void OnRoundPreStart(Event eEvent, const char[] szName, bool bDontBroadcast)
{
    g_iCurrentRound = GameRules_GetProp("m_totalRoundsPlayed");

    g_bForceT = false;
    g_bForceCT = false;

    int iOvertimePlaying = GameRules_GetProp("m_nOvertimePlaying");
    GamePhase eGamePhase = view_as<GamePhase>(GameRules_GetProp("m_gamePhase"));

    if (g_cvHalftime.BoolValue && eGamePhase == GAMEPHASE_PLAYING_FIRST_HALF)
    {
        int iRoundsBeforeHalftime = iOvertimePlaying ? g_cvMaxRounds.IntValue + ((2 * iOvertimePlaying - 1) * (g_cvOTMaxRounds.IntValue / 2)) : (g_cvMaxRounds.IntValue / 2);
        if (iRoundsBeforeHalftime > 0 && g_iRoundsPlayed == iRoundsBeforeHalftime - 1)
        {
            g_bHalftimeSwitch = true;
            g_bForceT = true;
            g_bForceCT = true;
        }
    }

    if (eGamePhase != GAMEPHASE_PLAYING_FIRST_HALF)
    {
        int iNumWinsToClinch = GetNumWinsToClinch();
        if (g_iCTScore == iNumWinsToClinch - 1)
            g_bForceT = true;
        if (g_iTScore == iNumWinsToClinch - 1)
            g_bForceCT = true;
    }

    if (g_cvMaxRounds.IntValue > 0)
    {
        int iLastRound = (g_cvMaxRounds.IntValue - 1) + (iOvertimePlaying * g_cvOTMaxRounds.IntValue);
        if (g_iCurrentRound == iLastRound)
        {
            g_bForceT = true;
            g_bForceCT = true;
        }
    }
}

public void OnRoundStart(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	ClearLooseC4Guards();
	ResetTCoordination(0);
	for (int client = 1; client <= MaxClients; client++)
		g_TSiteTouches[client] = 0;
	g_TCoordResolved = false;
	ResetAllBotReactions("round_start");
	for (int client = 1; client <= MaxClients; client++)
		ResetWeaponPickup(client);
    g_bFreezetimeEnd = false;
    g_bBombPlanted = false;
    ResetBombTiming();
    MD_Reset();
    DR_OnRoundStart();
	ResetRoundDrops();
	g_fRoundStart = GetGameTime();
	g_bHalftimeSwitch = false;

	g_bCTSaveLocked = false;
	g_fCTSaveConditionSince = 0.0;
	g_iLooseBombDropperSerial = 0;
	g_fNextLooseBombRescueAt = 0.0;
	ClearLooseBombRescue();

	UpdateAliveTeamCounts();

	bool bIsScenario = g_bIsBombScenario || g_bIsHostageScenario;
	int iTeam = g_bIsBombScenario ? CS_TEAM_CT : CS_TEAM_T;
	int iOppositeTeam = g_bIsBombScenario ? CS_TEAM_T : CS_TEAM_CT;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsFakeClient(i))
			continue;

		g_bSaveLocked[i] = false;
		g_fSaveConditionSince[i] = 0.0;
		ResetClientSaveTarget(i);
		ResetClientBombMove(i);
		g_fSaveLookAtDebugTime[i] = 0.0;

		if (!IsPlayerAlive(i))
			continue;

		g_bUncrouch[i] = IsItMyChance(50.0);
		g_bDontSwitch[i] = false;
		g_iTarget[i] = -1;
		g_iPrevTarget[i] = -1;

		g_fShootTimestamp[i] = 0.0;
		g_fAttackDebugTime[i] = 0.0;
		g_fCrouchTimestamp[i] = 0.0;
		g_fSniperRetreatCooldown[i] = 0.0;

		if (bIsScenario)
		{
			int iClientTeam = GetClientTeam(i);

			if (iClientTeam == iTeam)
				SetEntData(i, g_iBotMoraleOffset, -3);
			else if (g_bHalftimeSwitch && iClientTeam == iOppositeTeam)
				SetEntData(i, g_iBotMoraleOffset, 1);
		}
	}

	g_iAvgMoneyT = GetTeamAverageMoney(CS_TEAM_T);
	g_iAvgMoneyCT = GetTeamAverageMoney(CS_TEAM_CT);

	if (g_bIsCompetitive && g_hDropWeaponsTimer == null)
		g_hDropWeaponsTimer = CreateTimer(0.5, Timer_DropWeapons, _, TIMER_REPEAT);
}

public void OnRoundEnd(Event eEvent, const char[] szName, bool bDontBroadcast)
{
    MD_Reset();
	ClearLooseC4Guards();
	TraceTCoordEvent("round_end");
	ResetTCoordination(0);
	ResetAllBotReactions("round_end");
	g_bBombPlanted = false;
	ResetBombTiming();
	ClearLooseBombRescue();
	g_iLooseBombDropperSerial = 0;
	ResetRoundDrops();
	for (int client = 1; client <= MaxClients; client++)
		ResetWeaponPickup(client);
    DR_OnRoundEnd();

	if (g_hDropWeaponsTimer != null)
	{
		delete g_hDropWeaponsTimer;
		g_hDropWeaponsTimer = null;
	}

	g_bCTSaveLocked = false;
	g_fCTSaveConditionSince = 0.0;

	for (int i = 1; i <= MaxClients; i++)
	{
		g_bSaveLocked[i] = false;
		g_fSaveConditionSince[i] = 0.0;
		ResetClientSaveTarget(i);
		ResetClientBombMove(i);

	}

    int iEnt = -1;

    while ((iEnt = FindEntityByClassname(iEnt, "cs_team_manager")) != -1)
    {
        int iTeamNum = GetEntProp(iEnt, Prop_Send, "m_iTeamNum");
        int iScore = GetEntProp(iEnt, Prop_Send, "m_scoreTotal");

        if (iTeamNum == CS_TEAM_CT)
            g_iCTScore = iScore;
        else if (iTeamNum == CS_TEAM_T)
            g_iTScore = iScore;
    }

    g_iRoundsPlayed = GameRules_GetProp("m_totalRoundsPlayed");
}

public void OnFreezetimeEnd(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	g_bFreezetimeEnd = true;
	g_fFreezeTimeEnd = GetGameTime();
	UpdateAliveTeamCounts();
    MD_Opening();
}

public void OnBombPlanted(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	ClearLooseC4Guards();
    int coverCycles = g_TApproach.planting ? g_TApproach.coverCycles : -1;
    ClearTApproach();
    ResetTCoordination(0);
    g_bBombPlanted = true;
    ClearTPostPlantSave();
    ClearLooseBombRescue();
    DR_BlockTReplays();
    for (int client = 1; client <= MaxClients; client++)
        if (IsClientInGame(client) && GetClientTeam(client) != CS_TEAM_T)
            DR_StopClient(client, "bomb_planted");

	ResetBombTiming();
	GetActivePlantedBomb();
	if (TCoordRoundReady())
		TraceTCoordEvent("planted", coverCycles);
}

public void OnBombDefused(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	OnBombResolved();
}

public void OnBombDropped(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	ClearLooseC4Guards();
	ClearTApproach();
	ClearLooseBombRescue(true);
	g_fNextLooseBombRescueAt = 0.0;
	int client = GetClientOfUserId(eEvent.GetInt("userid"));
	g_iLooseBombDropperSerial = IsValidClient(client) ? GetClientSerial(client) : 0;
}

public void OnBombPickup(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	ClearLooseC4Guards();
	ClearTApproach();
	ClearLooseBombRescue(true);
	g_iLooseBombDropperSerial = 0;
}

public void OnBombExploded(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	OnBombResolved();
}

void OnBombResolved()
{
	TraceTCoordEvent("resolved");
	ResetTCoordination(0);
	g_TCoordResolved = true;
	g_bBombPlanted = false;
	ResetBombTiming();
}

public void OnPlayerJump(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iClient = GetClientOfUserId(eEvent.GetInt("userid"));
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient))
		return;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (i == iClient || !IsValidClient(i) || !IsPlayerAlive(i) || !IsFakeClient(i) || GetClientTeam(i) == GetClientTeam(iClient))
			continue;

		BotOnAudibleEvent(i, eEvent, iClient, 1100.0, PRIORITY_LOW, false);
	}
}

public void OnBombBeginPlant(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iPlanter = GetClientOfUserId(eEvent.GetInt("userid"));
    DR_StopClient(iPlanter, "bomb_beginplant");
	CaptureTApproachPlant(iPlanter, eEvent.GetInt("site"));
	if (!IsValidClient(iPlanter) || !IsPlayerAlive(iPlanter))
		return;

	float fPlanterPos[3];
	GetClientAbsOrigin(iPlanter, fPlanterPos);

	for (int i = 1; i <= MaxClients; i++)
	{
		if (i == iPlanter || !IsValidClient(i) || !IsPlayerAlive(i) || !IsFakeClient(i) || GetClientTeam(i) == GetClientTeam(iPlanter))
			continue;

		BotOnAudibleEvent(i, eEvent, iPlanter, 1100.0, PRIORITY_HIGH, true, false, fPlanterPos);
	}
}

public void OnBombAbortPlant(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	if (g_TApproach.planting)
	{
		TraceTCoordEvent("abortplant");
		ClearTApproach();
	}
}

public void OnPlayerDeath(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iClient = GetClientOfUserId(eEvent.GetInt("userid"));
	if (iClient > 0 && iClient <= MaxClients)
	{
        g_TSiteTouches[iClient] = 0;
        ResetTCoordination(iClient);
        ResetWeaponPickup(iClient);
        ClearDropClient(iClient);
        ClearClientLooseBombState(iClient);
        ResetClientBombTiming(iClient);
        MD_Invalidate(iClient);
        ResetBotReaction(iClient, "death");
        DR_OpeningLifecycle(iClient, "death");
        DR_StopGrenade(iClient, "death");
    }
	if (IsValidClient(iClient))
	{
		g_bSaveLocked[iClient] = false;
		g_fSaveConditionSince[iClient] = 0.0;
		g_fSaveLookAtDebugTime[iClient] = 0.0;
		g_fAttackDebugTime[iClient] = 0.0;
		ResetClientSaveTarget(iClient);
		ResetClientBombMove(iClient);

	}

	UpdateAliveTeamCounts();
}

void UpdateAliveTeamCounts()
{
	g_iAliveCountT = 0;
	g_iAliveCountCT = 0;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsPlayerAlive(i))
			continue;

		int iTeam = GetClientTeam(i);
		if (iTeam == CS_TEAM_T)
			g_iAliveCountT++;
		else if (iTeam == CS_TEAM_CT)
			g_iAliveCountCT++;
	}

	g_iAvgMoneyT = GetTeamAverageMoney(CS_TEAM_T);
	g_iAvgMoneyCT = GetTeamAverageMoney(CS_TEAM_CT);
}

public void OnWeaponZoom(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iClient = GetClientOfUserId(eEvent.GetInt("userid"));

	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return;

	g_fShootTimestamp[iClient] = GetGameTime();
}

public void OnWeaponFire(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iClient = GetClientOfUserId(eEvent.GetInt("userid"));
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return;

	char szWeaponName[32];
	eEvent.GetString("weapon", szWeaponName, sizeof(szWeaponName));

	if (g_cvReactionDebug.BoolValue && !IsClientReplay(iClient))
	{
		int iDefIndex = GetReactionEventWeaponDefIndex(szWeaponName);
		LogReactionEvent(iClient, "weapon_fire", "event", iDefIndex, -1, szWeaponName);
		if (g_sBotReaction[iClient].ownerSerial == GetClientSerial(iClient)
			&& BotReactionWaiting(g_sBotReaction[iClient], GetGameTime()) && IsReactionFirearm(iDefIndex))
			LogReactionEvent(iClient, "early_fire", "weapon_fire", iDefIndex, -1, szWeaponName);
	}

	if (IsValidClient(g_iTarget[iClient]) && StrEqual(szWeaponName, "weapon_deagle"))
	{
		float fTargetLoc[3];
		GetClientAbsOrigin(g_iTarget[iClient], fTargetLoc);

		float fRangeToEnemy = GetVectorDistance(g_fBotOrigin[iClient], fTargetLoc);
		if (fRangeToEnemy > 100.0)
			SetEntDataFloat(iClient, g_iFireWeaponOffset, GetEntDataFloat(iClient, g_iFireWeaponOffset) + Math_GetRandomFloat(0.20, 0.40));
	}

	if ((StrEqual(szWeaponName, "weapon_awp") || StrEqual(szWeaponName, "weapon_ssg08")) && IsItMyChance(50.0))
		RequestFrame(BeginQuickSwitch, GetClientUserId(iClient));

	if (StrEqual(szWeaponName, "weapon_flashbang"))
		CreateTimer(1.1, Timer_AvoidSelfFlash, GetClientUserId(iClient));
}

public void OnThinkPost(int iEnt)
{
	if (g_iProfileRankOffset != -1)
	{
		SetEntDataArray(iEnt, g_iProfileRankOffset, g_iProfileRank, MAXPLAYERS + 1, 4, g_bProfileRanksDirty);
		g_bProfileRanksDirty = false;
	}

	if (g_iPlayerColorOffset != -1)
		SetEntDataArray(iEnt, g_iPlayerColorOffset, g_iPlayerColor, MAXPLAYERS + 1);

	Address pEntAddr = GetEntityAddress(iEnt);
	for (int i = 1; i <= MaxClients; i++)
		if (IsValidClient(i) && IsFakeClient(i))
			SetCrosshairCode(pEntAddr, i, g_szCrosshairCode[i]);
}

public Action Timer_RefreshPlayerResourceData(Handle hTimer, int iUserId)
{
	int iClient = GetClientOfUserId(iUserId);
	if (!IsValidClient(iClient))
		return Plugin_Stop;

	SetPlayerTeammateColor(iClient);

	if (g_iPlayerResourceEntity != -1 && IsValidEntity(g_iPlayerResourceEntity))
		OnThinkPost(g_iPlayerResourceEntity);

	return Plugin_Stop;
}

public Action CS_OnBuyCommand(int iClient, const char[] szWeapon)
{
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return Plugin_Continue;

	int iTeam = GetClientTeam(iClient);
	int iAccount = GetEntProp(iClient, Prop_Send, "m_iAccount");
	bool bIsEco = IsTeamEcoRound(iTeam);
	if (g_bBuyingCheapDrop[iClient] && StrEqual(szWeapon, g_szPreviousBuy[iClient]))
		return Plugin_Continue;
	bool bIsFullSave = bIsEco && iAccount < 2000;

	if (strcmp(szWeapon, "vest") == 0 || strcmp(szWeapon, "vesthelm") == 0 || strcmp(szWeapon, "defuser") == 0)
		return bIsFullSave ? Plugin_Handled : Plugin_Continue;

	if (strcmp(szWeapon, "decoy") == 0)
		return Plugin_Handled;

	if (strcmp(szWeapon, "revolver") == 0)
		return Plugin_Handled;

	if (strcmp(szWeapon, "molotov") == 0 || strcmp(szWeapon, "incgrenade") == 0 ||
	    strcmp(szWeapon, "flashbang") == 0 || strcmp(szWeapon, "hegrenade") == 0 || strcmp(szWeapon, "smokegrenade") == 0)
		return bIsEco ? Plugin_Handled : Plugin_Continue;

	if (strcmp(szWeapon, "p250") == 0 || strcmp(szWeapon, "tec9") == 0 || strcmp(szWeapon, "fiveseven") == 0 ||
	    strcmp(szWeapon, "deagle") == 0 || strcmp(szWeapon, "elite") == 0 || strcmp(szWeapon, "cz75a") == 0 ||
	    strcmp(szWeapon, "hkp2000") == 0 || strcmp(szWeapon, "usp_silencer") == 0 || strcmp(szWeapon, "glock") == 0)
		return bIsFullSave ? Plugin_Handled : Plugin_Continue;

	if (bIsEco || HasIncomingDrop(iClient) || GetClaimedDrop(iClient, g_DropRecovery[iClient]) != -1)
		return Plugin_Handled;

	if (IsBlockedOddPrimaryBuy(szWeapon))
	{
		if (IsValidEntity(GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY)))
			return Plugin_Handled;

		CSWeaponID eRifle = (iTeam == CS_TEAM_T) ? CSWeapon_GALILAR : CSWeapon_FAMAS;
		CSWeaponID eSMG = (iTeam == CS_TEAM_T) ? CSWeapon_MAC10 : CSWeapon_MP9;

		if (iAccount >= CS_GetWeaponPrice(iClient, eRifle))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, (iTeam == CS_TEAM_T) ? "weapon_galilar" : "weapon_famas", true);
			return Plugin_Changed;
		}

		if (iAccount >= CS_GetWeaponPrice(iClient, eSMG))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, (iTeam == CS_TEAM_T) ? "weapon_mac10" : "weapon_mp9", true);
			return Plugin_Changed;
		}

		return Plugin_Handled;
	}

	if (GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY) != -1 &&
	    (strcmp(szWeapon, "galilar") == 0 || strcmp(szWeapon, "famas") == 0 || strcmp(szWeapon, "ak47") == 0 ||
	     strcmp(szWeapon, "m4a1") == 0 || strcmp(szWeapon, "ssg08") == 0 || strcmp(szWeapon, "aug") == 0 ||
	     strcmp(szWeapon, "sg556") == 0 || strcmp(szWeapon, "awp") == 0 || strcmp(szWeapon, "scar20") == 0 ||
	     strcmp(szWeapon, "g3sg1") == 0 || strcmp(szWeapon, "nova") == 0 || strcmp(szWeapon, "xm1014") == 0 ||
	     strcmp(szWeapon, "mag7") == 0 || strcmp(szWeapon, "m249") == 0 || strcmp(szWeapon, "negev") == 0 ||
	     strcmp(szWeapon, "mac10") == 0 || strcmp(szWeapon, "mp9") == 0 || strcmp(szWeapon, "mp7") == 0 ||
	     strcmp(szWeapon, "ump45") == 0 || strcmp(szWeapon, "p90") == 0 || strcmp(szWeapon, "bizon") == 0))
		return Plugin_Handled;

	int iEnemyAvgMoney = (iTeam == CS_TEAM_CT) ? g_iAvgMoneyT : g_iAvgMoneyCT;

	if ((strcmp(szWeapon, "ak47") == 0 || strcmp(szWeapon, "m4a1") == 0) && !g_bForceT && !g_bForceCT && !IsValidEntity(GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY)) && IsItMyChance(40.0) && iEnemyAvgMoney < 2500)
	{
		if (iTeam == CS_TEAM_T && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_MAC10))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_mac10", true);
			return Plugin_Changed;
		}
		else if (iTeam == CS_TEAM_CT && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_MP9))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_mp9", true);
			return Plugin_Changed;
		}
	}

	if (strcmp(szWeapon, "m4a1") == 0)
	{
		if (g_bUseM4A1S[iClient] && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_M4A1_SILENCER))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_m4a1_silencer", true);
			return Plugin_Changed;
		}

	}

	if (strcmp(szWeapon, "mac10") == 0 && IsItMyChance(40.0) && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_GALILAR))
	{
		ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_galilar", true);
		return Plugin_Changed;
	}

	if (strcmp(szWeapon, "mp9") == 0)
	{
		if (IsItMyChance(40.0) && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_FAMAS))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_famas", true);
			return Plugin_Changed;
		}

		if (IsItMyChance(15.0) && iAccount >= CS_GetWeaponPrice(iClient, CSWeapon_UMP45))
		{
			ReplaceWeapon(iClient, CS_SLOT_PRIMARY, "weapon_ump45", true);
			return Plugin_Changed;
		}
	}

	if ((strcmp(szWeapon, "tec9") == 0 || strcmp(szWeapon, "fiveseven") == 0) && g_bUseCZ75[iClient])
	{
		ReplaceWeapon(iClient, CS_SLOT_SECONDARY, "weapon_cz75a", true);
		return Plugin_Changed;
	}

	return Plugin_Continue;
}

public Action PTaH_WeaponCanUsePreHook(int iClient, int iWeapon, bool &bPickup)
{
	if (!IsValidClient(iClient) || !IsFakeClient(iClient) || !IsPlayerAlive(iClient) || !IsValidEntity(iWeapon))
		return Plugin_Continue;

	int owner = DropReservationOwner(iWeapon);
	if (owner != 0 && owner != iClient)
	{
		bPickup = false;
		return Plugin_Changed;
	}

	if (!ShouldSaveInsteadOfRetake(iClient) || GetClientTeam(iClient) != CS_TEAM_T)
		return Plugin_Continue;

	char szClassname[64];
	GetEntityClassname(iWeapon, szClassname, sizeof(szClassname));
	if (!StrEqual(szClassname, "weapon_c4"))
		return Plugin_Continue;

	bPickup = false;
	return Plugin_Changed;
}

public MRESReturn CCSBot_GetPartPosition(DHookReturn hReturn, DHookParam hParams)
{
	if (hParams == null)
		return MRES_Ignored;

	Address pPlayer = hParams.GetAddress(1);
	if (pPlayer == Address_Null)
		return MRES_Ignored;

	int iPlayer = GetClientFromAddress(pPlayer);
	int iPart = hParams.Get(2);

	if (!IsValidClient(iPlayer))
		return MRES_Ignored;

	int iBone = LookupBone(iPlayer, "head_0");
	if (iBone < 0 || iPart != 2)
		return MRES_Ignored;

	float fHeadPos[3], fUnused[3];
	GetBonePosition(iPlayer, iBone, fHeadPos, fUnused);
	fHeadPos[2] += 4.0;

	hReturn.SetVector(fHeadPos);
	return MRES_Override;
}

public MRESReturn CCSBot_CanSeeLooseBomb(int iClient, DHookReturn hReturn)
{
	if (g_bBombPlanted || !g_bIsBombScenario || !g_bFreezetimeEnd || !DR_IsClient(iClient))
		return MRES_Ignored;
	if (ShouldSaveInsteadOfRetake(iClient))
	{
		hReturn.Value = false;
		return MRES_Override;
	}

	if (hReturn.Value && GetClientTeam(iClient) == CS_TEAM_CT && !IsLooseBombDroppedByLiveT())
	{
		int bomb = FindLooseBomb();
		int handle = LoadFromAddress(g_pTheBots + view_as<Address>(g_iLooseBombOffset), NumberType_Int32);
		if (bomb != -1 && handle != -1 && handle == GetEntData(bomb, g_iEntityHandleOffset, 4))
			ObserveLooseC4(iClient, bomb);
	}
	return MRES_Ignored;
}

bool C4MoveConflicts(int client, const float requested[3])
{
	if (!g_C4MoveHook || !C4BlocksAutoTask(client) || g_C4IssuingMove[client]
		|| C4MovementInterrupted(client) || g_bSaveActiveCache[client])
		return false;

	C4MoveKind kind = g_C4Move[client].kind;
	if (C4StationKind(kind) && g_C4Move[client].reached)
		return C4StationWithinTolerance(client) && (GetVectorDistance(g_C4Move[client].goal, requested) > 48.0
			|| FloatAbs(g_C4Move[client].goal[2] - requested[2]) > 40.0);

	if (GetVectorDistance(g_C4Move[client].goal, requested) <= 48.0
		|| (g_C4Move[client].issued && GetVectorDistance(g_C4Move[client].step, requested) <= 48.0))
		return false;

	TaskType task = GetTask(client);
	if (kind == C4_Escape && task == ESCAPE_FROM_BOMB
		&& GetVectorDistance(requested, g_fBombPos) >= g_fBombBlastRadius && g_C4Move[client].issued)
		return true;
	if (kind == C4_Escape)
		return task == GUARD_TICKING_BOMB || task == MOVE_TO_LAST_KNOWN_ENEMY_POSITION
			|| GetVectorDistance(requested, g_fBombPos) <= 80.0;
	return task == ESCAPE_FROM_BOMB || task == MOVE_TO_LAST_KNOWN_ENEMY_POSITION
		|| (C4StationKind(kind) && task == SEEK_AND_DESTROY && g_C4Move[client].issued)
		|| (kind == C4_Retake && task == GUARD_BOMB_DEFUSER && g_C4Move[client].issued);
}

public MRESReturn CCSBot_MoveTo(int iClient, DHookParam hParams)
{
	if (!IsValidClient(iClient) || !IsFakeClient(iClient) || hParams == null)
		return MRES_Ignored;

    if (DR_OwnsGrenade(iClient) && g_DRGrenade[iClient].stage == DR_GrenadeStagePlaying)
    {
        DR_UpdateGrenade(iClient);
        if (DR_OwnsGrenade(iClient) && g_DRGrenade[iClient].stage == DR_GrenadeStagePlaying)
            return MRES_Supercede;
    }

	if (g_bIssuingSaveMove[iClient])
		return MRES_Ignored;

	if (g_C4IssuingMove[iClient])
		return MRES_Ignored;

	if (!hParams.IsNull(1))
	{
		float target[3];
		hParams.GetVector(1, target);
				bool retreat = hParams.Get(2) == view_as<int>(RETREAT_ROUTE);
		if (!retreat && C4MoveConflicts(iClient, target))
			return MRES_Supercede;
		if (C4BlocksAutoTask(iClient) && g_C4Move[iClient].issued
			&& (retreat || C4MovementInterrupted(iClient))
			&& GetVectorDistance(target, g_C4Move[iClient].step) > 48.0)
			g_C4Move[iClient].lost = true;
	}

	MRESReturn guard = OverrideTGuardDeparture(iClient, hParams);
	if (guard != MRES_Ignored)
		return guard;

	if (!g_bSaveActiveCache[iClient])
		return MRES_Ignored;

	if (IsSavingBotUnderDirectThreat(iClient))
		return MRES_Ignored;

	return MRES_Supercede;
}

public MRESReturn CCSBot_SetLookAtLinux(DHookParam hParams)
{
	if (hParams == null)
		return MRES_Ignored;
	return CCSBot_SetLookAt(GetClientFromAddress(view_as<Address>(hParams.Get(8))), hParams);
}

public MRESReturn CCSBot_SetLookAt(int iClient, DHookParam hParams)
{
	if (!IsValidClient(iClient) || !IsFakeClient(iClient) || hParams == null)
        return MRES_Ignored;

    bool bPosNull = hParams.IsNull(2);

	char szDesc[64];
	DHookGetParamString(hParams, 1, szDesc, sizeof(szDesc));
	int iTeam = GetClientTeam(iClient);
	bool bSaveActive = g_bSaveActiveCache[iClient];

	if (strcmp(szDesc, "Defuse bomb") == 0 || strcmp(szDesc, "Use entity") == 0 || strcmp(szDesc, "Open door") == 0 || strcmp(szDesc, "Hostage") == 0 || strcmp(szDesc, "Avoid Flashbang") == 0)
	{
		if (bSaveActive && iTeam == CS_TEAM_CT && strcmp(szDesc, "Defuse bomb") == 0)
		{
			LogCTCommittedSaveObjectiveBlock(iClient, "SetLookAt", "Defuse bomb");
			LogSaveLookAtDebug(iClient, szDesc, true);
			return MRES_Supercede;
		}

		return MRES_Ignored;
	}
	else if (strcmp(szDesc, "Blind") == 0 || strcmp(szDesc, "Face outward") == 0)
	{
		if (bSaveActive)
		{
			LogSaveLookAtDebug(iClient, szDesc, false);
			return MRES_Ignored;
		}

		return MRES_Supercede;
	}
	else if (strcmp(szDesc, "Breakable") == 0 || strcmp(szDesc, "Plant bomb on floor") == 0)
	{
		if (bSaveActive && iTeam == CS_TEAM_T && strcmp(szDesc, "Plant bomb on floor") == 0)
		{
			LogSaveLookAtDebug(iClient, szDesc, true);
			return MRES_Supercede;
		}

		if (bSaveActive)
		{
			LogSaveLookAtDebug(iClient, szDesc, false);
			return MRES_Ignored;
		}

		g_bDontSwitch[iClient] = true;
		CreateTimer(5.0, Timer_EnableSwitch, GetClientUserId(iClient));
		return strcmp(szDesc, "Plant bomb on floor") == 0 ? MRES_Supercede : MRES_Ignored;
	}
	else if (bSaveActive && strcmp(szDesc, "Noise") != 0 && strcmp(szDesc, "Nearby enemy gunfire") != 0)
	{
		LogSaveLookAtDebug(iClient, szDesc, false);
		return MRES_Ignored;
	}
	else if (strcmp(szDesc, "Last Enemy Position") == 0)
	{
		if (bPosNull)
			return MRES_Ignored;
		return MRES_Ignored;
	}
	else if (strcmp(szDesc, "Noise") == 0)
	{
		if (bPosNull)
			return MRES_Ignored;

		bool bIsWalking = !!GetEntProp(iClient, Prop_Send, "m_bIsWalking");
		float fClientEyes[3], fNoisePos[3];
		GetClientEyePosition(iClient, fClientEyes);
		DHookGetParamVector(hParams, 2, fNoisePos);

		if (IsItMyChance(15.0) && IsPointVisible(fClientEyes, fNoisePos) && LineGoesThroughSmoke(fClientEyes, fNoisePos) && !bIsWalking)
			DHookSetParam(hParams, 7, true);
        DR_StopGrenade(iClient, "noise");
		if (BotMimic_IsPlayerMimicing(iClient))
			BotMimic_StopPlayerMimic(iClient);

        int iCurrentWeapon = GetEntPropEnt(iClient, Prop_Send, "m_hActiveWeapon");
        if (IsValidEntity(iCurrentWeapon) && HasEntProp(iCurrentWeapon, Prop_Send, "m_iItemDefinitionIndex")
            && eItems_GetWeaponSlotByWeapon(iCurrentWeapon) == CS_SLOT_KNIFE
            && GetTask(iClient) != ESCAPE_FROM_BOMB && GetTask(iClient) != ESCAPE_FROM_FLAMES)
            BotEquipBestWeapon(iClient, true);

		g_bDontSwitch[iClient] = true;
		CreateTimer(5.0, Timer_EnableSwitch, GetClientUserId(iClient));

		fNoisePos[2] += 25.0;
		DHookSetParamVector(hParams, 2, fNoisePos);
		return MRES_ChangedHandled;
	}
	else if (strcmp(szDesc, "Nearby enemy gunfire") == 0)
	{
		if (bPosNull)
			return MRES_Ignored;

		float fPos[3];
		DHookGetParamVector(hParams, 2, fPos);
		fPos[2] += 25.0;
		DHookSetParamVector(hParams, 2, fPos);
		return MRES_ChangedHandled;
	}
	else
	{
		if (bPosNull)
			return MRES_Ignored;

		float fPos[3];
		DHookGetParamVector(hParams, 2, fPos);
		fPos[2] += 25.0;
		DHookSetParamVector(hParams, 2, fPos);
		return MRES_ChangedHandled;
	}
}

public MRESReturn CCSBot_PickNewAimSpot(int iClient, DHookParam hParams)
{
	if (!IsValidClient(iClient) || !IsFakeClient(iClient))
		return MRES_Ignored;

    if (!g_bIsProBot[iClient])
        return MRES_Ignored;

    SelectBestTargetPos(iClient, g_fTargetPos[iClient]);

    if (!IsValidClient(g_iTarget[iClient]) || !IsPlayerAlive(g_iTarget[iClient]) || g_fTargetPos[iClient][2] == 0.0)
        return MRES_Ignored;

    SetEntDataVector(iClient, g_iBotTargetSpotOffset, g_fTargetPos[iClient]);
    return MRES_Ignored;
}

int GetReactionActiveWeaponDefIndex(int iClient)
{
	if (!IsValidClient(iClient))
		return -1;

	int iWeapon = GetEntPropEnt(iClient, Prop_Send, "m_hActiveWeapon");
	if (iWeapon <= MaxClients || !IsValidEntity(iWeapon) || !HasEntProp(iWeapon, Prop_Send, "m_iItemDefinitionIndex"))
		return -1;

	return GetEntProp(iWeapon, Prop_Send, "m_iItemDefinitionIndex");
}

bool IsReactionFirearm(int iDefIndex)
{
	if (iDefIndex < 0 || eItems_GetWeaponNumByDefIndex(iDefIndex) == -1)
		return false;

	int iSlot = eItems_GetWeaponSlotByDefIndex(iDefIndex);
	return iSlot == CS_SLOT_PRIMARY || iSlot == CS_SLOT_SECONDARY;
}

int GetReactionEventWeaponDefIndex(const char[] szWeaponName)
{
	if (szWeaponName[0] == '\0')
		return -1;

	char szClassName[48];
	if (StrContains(szWeaponName, "weapon_", false) == 0)
		strcopy(szClassName, sizeof(szClassName), szWeaponName);
	else
		Format(szClassName, sizeof(szClassName), "weapon_%s", szWeaponName);

	return eItems_GetWeaponDefIndexByClassName(szClassName);
}

void LogReactionEvent(int iClient, const char[] szEvent, const char[] szReason, int iDefIndex, int iButtons, const char[] szWeaponName = "-")
{
	if (g_cvReactionDebug == null || !g_cvReactionDebug.BoolValue)
		return;

	int iOwnerSerial = g_sBotReaction[iClient].ownerSerial;
	if (iOwnerSerial == 0 && IsValidClient(iClient))
		iOwnerSerial = GetClientSerial(iClient);

	LogMessage("[BotReaction] event=%s reason=%s cycle_id=%d client=%d owner_serial=%d enemy_serial=%d cmdnum=%d firstSeenAt=%.6f delay=%.6f readyAt=%.6f now=%.6f defindex=%d pre_buttons=%d buttons=%d weapon=%s",
		szEvent, szReason, g_iReactionCycleId[iClient], iClient, iOwnerSerial, g_sBotReaction[iClient].enemySerial,
		g_iReactionCmdNum[iClient], g_sBotReaction[iClient].firstSeenAt,
		g_sBotReaction[iClient].readyAt - g_sBotReaction[iClient].firstSeenAt, g_sBotReaction[iClient].readyAt,
		GetGameTime(), iDefIndex, g_iReactionPreButtons[iClient], iButtons, szWeaponName);
}

void ResetBotReaction(int iClient, const char[] szReason)
{
	if (!g_sBotReaction[iClient].active)
		return;

	if (g_cvReactionDebug != null && g_cvReactionDebug.BoolValue)
		LogReactionEvent(iClient, "cancel", szReason, GetReactionActiveWeaponDefIndex(iClient), -1);

	BotReactionReset(g_sBotReaction[iClient]);
	g_iReactionCycleId[iClient] = 0;
	g_bReactionReadyLogged[iClient] = false;
}

void ResetAllBotReactions(const char[] szReason)
{
	for (int iClient = 1; iClient <= MaxClients; iClient++)
		ResetBotReaction(iClient, szReason);
}

public void OnPlayerRunCmdPre(int iClient, int iButtons, int iImpulse, const float fVel[3], const float fAngles[3], int iWeapon, int iSubtype, int iCmdNum, int iTickCount, int iSeed, const int iMouse[2])
{
	if (iClient >= 1 && iClient <= MaxClients && g_cvReactionDebug.BoolValue)
	{
		g_iReactionCmdNum[iClient] = iCmdNum;
		g_iReactionPreButtons[iClient] = iButtons;
	}
    if (DR_TReplayBlocked(iClient))
    {
        DR_StopClient(iClient, "postplant_blocked");
        DR_StopGrenade(iClient, "postplant_blocked");
        if (BotMimic_IsPlayerMimicing(iClient)) BotMimic_StopPlayerMimic(iClient);
    }
	UpdateBotReaction(iClient);
}

void UpdateBotReaction(int iClient)
{
	if (iClient < 1 || iClient > MaxClients)
		return;

	if (!IsValidClient(iClient) || !IsFakeClient(iClient) || IsClientReplay(iClient) || !IsPlayerAlive(iClient))
	{
		ResetBotReaction(iClient, "invalid_owner");
		return;
	}

	int iTeam = GetClientTeam(iClient);
	if ((iTeam != CS_TEAM_T && iTeam != CS_TEAM_CT) || GameRules_GetProp("m_bFreezePeriod") != 0)
	{
		ResetBotReaction(iClient, "freeze_or_team");
		return;
	}

	int iEnemy = BotGetEnemy(iClient);
	if (!IsValidClient(iEnemy) || IsClientReplay(iEnemy) || !IsPlayerAlive(iEnemy))
	{
		ResetBotReaction(iClient, "invalid_enemy");
		return;
	}

	int iEnemyTeam = GetClientTeam(iEnemy);
	if ((iEnemyTeam != CS_TEAM_T && iEnemyTeam != CS_TEAM_CT) || iEnemyTeam == iTeam)
	{
		ResetBotReaction(iClient, "enemy_team");
		return;
	}
	if (GetEntData(iClient, g_iEnemyVisibleOffset, 1) == 0)
	{
		ResetBotReaction(iClient, "not_visible");
		return;
	}

	int iOwnerSerial = GetClientSerial(iClient);
	int iEnemySerial = GetClientSerial(iEnemy);
	if (BotReactionNeedsStart(g_sBotReaction[iClient], iOwnerSerial, iEnemySerial))
	{
		ResetBotReaction(iClient, "identity_change");
		if (g_iReactionNextCycle == 2147483647)
			g_iReactionNextCycle = 0;
		g_iReactionCycleId[iClient] = ++g_iReactionNextCycle;
		BotReactionBegin(g_sBotReaction[iClient], iOwnerSerial, iEnemySerial, GetGameTime(), BotReactionSampleDelay());
		if (g_cvReactionDebug.BoolValue)
			LogReactionEvent(iClient, "begin", "visible", GetReactionActiveWeaponDefIndex(iClient), g_iReactionPreButtons[iClient]);
	}
}

int FilterBotReactionButtons(int iClient, int iButtons)
{
	if (iClient < 1 || iClient > MaxClients || !IsValidClient(iClient) || !IsFakeClient(iClient) || IsClientReplay(iClient) || !IsPlayerAlive(iClient))
		return iButtons;

	if (g_sBotReaction[iClient].ownerSerial != GetClientSerial(iClient) || !BotReactionWaiting(g_sBotReaction[iClient], GetGameTime()))
		return iButtons;

	int iDefIndex = GetReactionActiveWeaponDefIndex(iClient);
	return BotReactionFilterMask(iButtons, true, IsReactionFirearm(iDefIndex), iDefIndex == DEFIDX_REVOLVER);
}

public MRESReturn BotReaction_ContinueBurst(int iWeapon)
{
	if (iWeapon <= MaxClients || !IsValidEntity(iWeapon) || !HasEntProp(iWeapon, Prop_Send, "m_hOwnerEntity"))
		return MRES_Ignored;

	int iClient = GetEntPropEnt(iWeapon, Prop_Send, "m_hOwnerEntity");
	if (!IsValidClient(iClient) || GetEntPropEnt(iClient, Prop_Send, "m_hActiveWeapon") != iWeapon)
		return MRES_Ignored;

	return FilterBotReactionButtons(iClient, IN_ATTACK) == 0 ? MRES_Supercede : MRES_Ignored;
}

public void OnPlayerRunCmdPost(int iClient, int iButtons, int iImpulse, const float fVel[3], const float fAngles[3], int iWeapon, int iSubtype, int iCmdNum, int iTickCount, int iSeed, const int iMouse[2])
{
	if (!g_cvReactionDebug.BoolValue || iClient < 1 || iClient > MaxClients || !IsValidClient(iClient)
		|| !g_sBotReaction[iClient].active || g_sBotReaction[iClient].ownerSerial != GetClientSerial(iClient))
		return;

	bool bWaiting = BotReactionWaiting(g_sBotReaction[iClient], GetGameTime());
	int iDefIndex = GetReactionActiveWeaponDefIndex(iClient);
	if (!bWaiting && !g_bReactionReadyLogged[iClient])
	{
		g_bReactionReadyLogged[iClient] = true;
		LogReactionEvent(iClient, "ready", "deadline", iDefIndex, iButtons);
	}
	else if (bWaiting && BotReactionFilterMask(iButtons, true, IsReactionFirearm(iDefIndex), iDefIndex == DEFIDX_REVOLVER) != iButtons)
	{
		LogReactionEvent(iClient, "early_button", "post", iDefIndex, iButtons);
	}
}

public Action OnPlayerRunCmd(int iClient, int &iButtons, int &iImpulse, float fVel[3], float fAngles[3], int &iWeapon, int &iSubtype, int &iCmdNum, int &iTickCount, int &iSeed, int iMouse[2])
{
	Action eResult = ProcessBotPlayerRunCmd(iClient, iButtons, iImpulse, fVel, fAngles, iWeapon, iSubtype, iCmdNum, iTickCount, iSeed, iMouse);
	int iFilteredButtons = FilterBotReactionButtons(iClient, iButtons);
	if (iFilteredButtons != iButtons)
	{
		iButtons = iFilteredButtons;
		if (eResult == Plugin_Continue)
			return Plugin_Changed;
	}
	return eResult;
}

bool IsBotPlantingOrDefusing(int client)
{
	TaskType task = GetTask(client);
	if (task == PLANT_BOMB || task == DEFUSE_BOMB || GetEntProp(client, Prop_Send, "m_bIsDefusing"))
		return true;

	int active = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon");
	return IsValidEntity(active) && active == GetPlayerWeaponSlot(client, CS_SLOT_C4)
		&& GetEntProp(active, Prop_Send, "m_bStartedArming") != 0;
}

Action ProcessBotPlayerRunCmd(int iClient, int &iButtons, int &iImpulse, float fVel[3], float fAngles[3], int &iWeapon, int &iSubtype, int &iCmdNum, int &iTickCount, int &iSeed, int iMouse[2])
{
	#pragma unused iMouse
    if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
        return Plugin_Continue;

    if (!g_bFreezetimeEnd && g_DropOrder[iClient].receiverSerial != 0)
        ProcessDropOrder(iClient);

	GetClientAbsOrigin(iClient, g_fBotOrigin[iClient]);

	if (IsBotMimicBlockedPhase())
	{
		ResetWeaponPickup(iClient);
		if (BotMimic_IsPlayerMimicing(iClient))
			BotMimic_StopPlayerMimic(iClient);

	}

	g_iActiveWeapon[iClient] = GetEntPropEnt(iClient, Prop_Send, "m_hActiveWeapon");
	if (!IsValidEntity(g_iActiveWeapon[iClient]))
		return Plugin_Continue;

	if (!g_bFreezetimeEnd)
		return Plugin_Continue;

	float fNow = GetGameTime();
	int iDefIndex = GetEntProp(g_iActiveWeapon[iClient], Prop_Send, "m_iItemDefinitionIndex");
	BlockBotDisruptiveAltFire(iDefIndex, iButtons);

	float fPlayerVelocity[3];
	GetEntPropVector(iClient, Prop_Data, "m_vecAbsVelocity", fPlayerVelocity);
	fPlayerVelocity[2] = 0.0;
	float fSpeed = GetVectorLength(fPlayerVelocity);

	float fMoveDelta = GetVectorDistance(g_fBotOrigin[iClient], g_fLastNavUpdate[iClient]);
	if (fMoveDelta > 32.0 || g_pCurrArea[iClient] == INVALID_NAV_AREA)
	{
		g_pCurrArea[iClient] = NavMesh_GetNearestArea(g_fBotOrigin[iClient]);
		Array_Copy(g_fBotOrigin[iClient], g_fLastNavUpdate[iClient], 3);
	}

	bool timedBomb = g_bBombPlanted && DR_FormalRound() && !DR_Paused();
	if (timedBomb && GetClientTeam(iClient) == CS_TEAM_CT && GetTask(iClient) != ESCAPE_FROM_FLAMES
		&& GetEntProp(iClient, Prop_Send, "m_bIsDefusing"))
	{
		int bomb = GetActivePlantedBomb();
		if (bomb != -1 && GetActiveCTDefuser(bomb) == iClient && IsDefuseInTime(bomb))
		{
			g_bSaveActiveCache[iClient] = false;
			if (!g_bHoldDefuse[iClient])
				return Plugin_Continue;
			iButtons |= IN_USE;
			iButtons &= ~(IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP);
			fVel[0] = 0.0;
			fVel[1] = 0.0;
			return Plugin_Changed;
		}
	}

	bool bShouldSaveInsteadOfRetake = ShouldSaveInsteadOfRetake(iClient);
	g_bSaveActiveCache[iClient] = bShouldSaveInsteadOfRetake;

	int iButtonsIn = iButtons;
	bool bCTPlantedBombAttackRebuild = g_bBombPlanted && GetClientTeam(iClient) == CS_TEAM_CT && g_bIsProBot[iClient];
	bool bWeaponCoveredByPluginFire = bCTPlantedBombAttackRebuild && IsPluginFireCoveredWeapon(iDefIndex);
	DispositionType eDispositionBeforeSave;
	if (g_cvAttackDebug.IntValue >= 1)
		eDispositionBeforeSave = GetDisposition(iClient);
	if (bWeaponCoveredByPluginFire)
		iButtons &= ~IN_ATTACK;
	int iButtonsAfterPreClear = iButtons;

	if (bShouldSaveInsteadOfRetake)
	{
		ResetWeaponPickup(iClient);
		ProcessRetakeSaveBehavior(iClient, iButtons);
		if (g_bSaveSettled[iClient])
		{
			iButtons &= ~(IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP);
			fVel[0] = 0.0;
			fVel[1] = 0.0;
			fVel[2] = 0.0;
		}
		LogRetakeSaveDebug(iClient);
		return Plugin_Changed;
	}
	else
	{
		LogRetakeSaveDebug(iClient);
	}

    if (DR_HandleOpening(iClient, DR_VisibleEnemy(iClient)))
    {
        ResetWeaponPickup(iClient);
        return Plugin_Continue;
    }

	int iPrimary = GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY);
	if (IsValidEntity(iPrimary) && fNow >= g_fSniperRetreatCooldown[iClient] && !IsEvacuatingC4(iClient))
	{
		int iPrimaryDef = GetEntProp(iPrimary, Prop_Send, "m_iItemDefinitionIndex");
		if (iPrimaryDef == DEFIDX_AWP || iPrimaryDef == DEFIDX_SSG08)
		{
			bool bTargetAlive = IsValidClient(g_iTarget[iClient]) && IsPlayerAlive(g_iTarget[iClient]);
			if (bTargetAlive || GetEntData(iClient, g_iBotNearbyEnemiesOffset) > 1)
			{
				BotTryToRetreat(iClient, 400.0, 1.5);
				g_fSniperRetreatCooldown[iClient] = fNow + 3.0;
			}
		}
	}

	if ((g_iAliveCountT == 0 || g_iAliveCountCT == 0) && !g_bDontSwitch[iClient] && !IsBotPlantingOrDefusing(iClient))
	{
		SwitchWeapon(iClient, GetPlayerWeaponSlot(iClient, CS_SLOT_KNIFE));

		if (BotMimic_IsPlayerMimicing(iClient))
			BotMimic_StopPlayerMimic(iClient);

	}

    if (!IsBotMimicBlockedPhase())
        DR_TryGrenade(iClient);

	if (GetDisposition(iClient) == SELF_DEFENSE && !bShouldSaveInsteadOfRetake)
		SetDisposition(iClient, ENGAGE_AND_INVESTIGATE);

	if (g_pCurrArea[iClient] != INVALID_NAV_AREA)
	{
		int iAreaFlags = NavMeshArea_GetFlags(g_pCurrArea[iClient]);

		if (iAreaFlags & NAV_MESH_WALK)
			iButtons |= IN_SPEED;
		if (iAreaFlags & NAV_MESH_RUN)
			iButtons &= ~IN_SPEED;
	}

    DR_UpdateGrenade(iClient);

	if (IsSafe(iClient))
	{
		iButtons &= ~IN_SPEED;
		if (g_bIsProBot[iClient] && !g_bDontSwitch[iClient] && !BotIsHiding(iClient)
            && !DR_HoldsGrenadePosition(iClient) && DR_GrenadeIdle(iClient) && !IsBotPlantingOrDefusing(iClient))
			SwitchWeapon(iClient, GetPlayerWeaponSlot(iClient, CS_SLOT_KNIFE));
	}

	if (timedBomb && CanPlanBombMovement(iClient))
	{
		if (GetClientTeam(iClient) == CS_TEAM_CT)
		{
			TaskType task = GetTask(iClient);
			if (g_bRetakeMustRun[iClient] && (task == DEFUSE_BOMB || task == FIND_TICKING_BOMB
				|| (g_C4Move[iClient].kind == C4_Retake && C4BlocksAutoTask(iClient))))
				iButtons &= ~IN_SPEED;
		}
	}

	if (g_bIsProBot[iClient])
	{
		if (!CanScanWeaponPickup(iClient))
			ResetWeaponPickup(iClient);
		else if (HasPendingWeaponPickup(iClient))
			ProcessWeaponPickup(iClient);
		else if (fNow >= g_fWeaponPickupCooldown[iClient])
		{
			g_fWeaponPickupCooldown[iClient] = fNow + 0.5;
			ProcessWeaponPickup(iClient);
		}

		ProcessBombGuardClearBehavior(iClient, iButtons);

		if (GetDisposition(iClient) != IGNORE_ENEMIES)
			ProcessCombat(iClient, iButtons, fVel, fAngles, iDefIndex, fSpeed, fNow);
	}

    if (DR_HoldsGrenadePosition(iClient))
    {
        fVel[0] = 0.0;
        fVel[1] = 0.0;
        iButtons &= ~(IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP);
    }

    // The core may have processed this command before the business started playback.
    if (DR_OwnsGrenade(iClient) && !g_DRGrenade[iClient].firstFrame
        && (g_DRGrenade[iClient].stage == DR_GrenadeStagePlaying || DR_HoldsGrenadePosition(iClient)))
        iButtons &= ~(IN_ATTACK | IN_ATTACK2);

	ApplyC4MovementInput(iClient, iButtons, fVel);

	int iButtonsAfterCombat = iButtons;
	LogAttackStateDebug(iClient, iButtonsIn, iButtonsAfterPreClear, iButtonsAfterCombat, iButtons,
		eDispositionBeforeSave, iDefIndex, bWeaponCoveredByPluginFire, false);

	return Plugin_Changed;
}

float GetRoundTimeLeft()
{
	return float(GameRules_GetProp("m_iRoundTime")) - (GetGameTime() - GameRules_GetPropFloat("m_fRoundStartTime"));
}

bool ShouldPrioritizeBombOverWeapons(int client)
{
	int team = GetClientTeam(client);
	if (g_bBombPlanted)
		return team == CS_TEAM_CT;
	if (!g_bIsBombScenario || !g_bFreezetimeEnd || team != CS_TEAM_T)
		return false;
	if (IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4)))
		return GetRoundTimeLeft() <= 35.0;

	int bomb = EntRefToEntIndex(g_iLooseBombRescueRef);
	return g_iLooseBombRescueSerial != 0 && GetClientSerial(client) == g_iLooseBombRescueSerial
		&& IsLooseBombOnGround(bomb);
}

bool CanPursueWeaponPickup(int client)
{
	TaskType task = GetTask(client);
	return !MD_Busy(client) && !DR_Paused() && !C4BlocksAutoTask(client) && !IsTApproachMember(client)
		&& !IsBotPlantingOrDefusing(client) && !ShouldPrioritizeBombOverWeapons(client)
		&& task != ESCAPE_FROM_BOMB && task != ESCAPE_FROM_FLAMES
		&& !IsBotReplayControlled(client);
}

bool CanScanWeaponPickup(int client)
{
	TaskType task = GetTask(client);
	return !g_bBombPlanted && task != COLLECT_HOSTAGES && task != RESCUE_HOSTAGES && task != GUARD_LOOSE_BOMB
		&& !HasIncomingDrop(client) && g_DropRecovery[client].weaponRef == 0 && CanPursueWeaponPickup(client);
}

void ClearWeaponPickupScan(int client)
{
	delete g_WeaponPickupCandidates[client];
	g_iWeaponPickupCursor[client] = 0;
	g_iWeaponPickupScanRule[client] = 0;
	CancelBotNavWork(client, BotNav_WeaponPickup);
}

void ResetWeaponPickup(int client)
{
	ClearWeaponPickupScan(client);
	g_iWeaponPickupRef[client] = 0;
}

bool HasPendingWeaponPickup(int client)
{
	return g_BotNavWork[client][BotNav_WeaponPickup].serial != 0;
}

void ProcessWeaponPickup(int iClient)
{
	static const char szClassnames[][] = {
		"weapon_ak47", "weapon_m4a1", "weapon_galilar", "weapon_famas", "weapon_mac10", "weapon_mp9",
		"weapon_deagle", "weapon_tec9", "weapon_fiveseven", "weapon_p250", "weapon_hkp2000"
	};
	static const int iPrimaryRules = 6;
	static const int iSkipGroup[] = {0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 7};
	static const int iSkipLists[][8] = {
		{DEFIDX_AK47, DEFIDX_AWP},
		{DEFIDX_AK47, DEFIDX_AWP, DEFIDX_M4A4, DEFIDX_M4A1S},
		{DEFIDX_AK47, DEFIDX_AWP, DEFIDX_M4A4, DEFIDX_M4A1S, DEFIDX_FAMAS, DEFIDX_GALIL},
		{DEFIDX_AK47, DEFIDX_AWP, DEFIDX_M4A4, DEFIDX_M4A1S, DEFIDX_FAMAS, DEFIDX_GALIL, DEFIDX_MAC10, DEFIDX_MP9},
		{DEFIDX_DEAGLE},
		{DEFIDX_DEAGLE, DEFIDX_TEC9, DEFIDX_FIVESEVEN, DEFIDX_CZ75, DEFIDX_DUALIES},
		{DEFIDX_DEAGLE, DEFIDX_TEC9, DEFIDX_FIVESEVEN, DEFIDX_CZ75, DEFIDX_P250, DEFIDX_DUALIES},
		{DEFIDX_DEAGLE, DEFIDX_TEC9, DEFIDX_FIVESEVEN, DEFIDX_CZ75, DEFIDX_P250, DEFIDX_P2000, DEFIDX_USPS, DEFIDX_DUALIES}
	};

	float fClientEyes[3];
	GetClientEyePosition(iClient, fClientEyes);

	int selectedRef;
	if (g_iWeaponPickupRef[iClient] != 0)
	{
		int rule = g_iWeaponPickupRule[iClient];
		int slot = rule < iPrimaryRules ? CS_SLOT_PRIMARY : CS_SLOT_SECONDARY;
		BotNavStatus status = TryPickupWeapon(iClient, szClassnames[rule], iSkipLists[iSkipGroup[rule]],
			sizeof(iSkipLists[]), slot, fClientEyes, g_fBotOrigin[iClient], selectedRef);
		if (status != BotNav_Unreachable)
			return;
		ResetWeaponPickup(iClient);
	}

	for (int rule = g_iWeaponPickupScanRule[iClient]; rule < sizeof(szClassnames); rule++)
	{
		int slot = rule < iPrimaryRules ? CS_SLOT_PRIMARY : CS_SLOT_SECONDARY;
		BotNavStatus status = TryPickupWeapon(iClient, szClassnames[rule], iSkipLists[iSkipGroup[rule]],
			sizeof(iSkipLists[]), slot, fClientEyes, g_fBotOrigin[iClient], selectedRef);
		if (status == BotNav_Pending)
		{
			g_iWeaponPickupScanRule[iClient] = rule;
			return;
		}
		ClearWeaponPickupScan(iClient);
		if (status == BotNav_Reachable)
		{
			g_iWeaponPickupRule[iClient] = rule;
			g_iWeaponPickupRef[iClient] = selectedRef;
			return;
		}
	}
}

void ProcessCombat(int iClient, int &iButtons, float fVel[3], float fAngles[3], int iDefIndex, float fSpeed, float fNow)
{
	g_iTarget[iClient] = BotGetEnemy(iClient);

	float fTargetDistance;
	int iZoomLevel;
	bool evacuating = IsEvacuatingC4(iClient);
	bool bIsEnemyVisible = !!GetEntData(iClient, g_iEnemyVisibleOffset);
	bool bIsHiding = BotIsHiding(iClient);
	bool bIsDucking = !!(GetEntityFlags(iClient) & FL_DUCKING);
	bool bIsReloading = IsPlayerReloading(iClient);
	bool bResumeZoom = !!GetEntProp(iClient, Prop_Send, "m_bResumeZoom");

	if (bResumeZoom)
		g_fShootTimestamp[iClient] = fNow;

	if (HasEntProp(g_iActiveWeapon[iClient], Prop_Send, "m_zoomLevel"))
		iZoomLevel = GetEntProp(g_iActiveWeapon[iClient], Prop_Send, "m_zoomLevel");

	if (bIsHiding && (iDefIndex == DEFIDX_AUG || iDefIndex == DEFIDX_SG556) && iZoomLevel == 0)
		iButtons |= IN_ATTACK2;
	else if (!bIsHiding && (iDefIndex == DEFIDX_AUG || iDefIndex == DEFIDX_SG556) && iZoomLevel == 1)
		iButtons |= IN_ATTACK2;

	if (bIsHiding && g_bUncrouch[iClient])
		iButtons &= ~IN_DUCK;

	if (!IsValidClient(g_iTarget[iClient]) || !IsPlayerAlive(g_iTarget[iClient]) || g_fTargetPos[iClient][2] == 0.0)
	{
		g_iPrevTarget[iClient] = g_iTarget[iClient];
		return;
	}

	if (BotMimic_IsPlayerMimicing(iClient))
	{

		BotMimic_StopPlayerMimic(iClient);
	}

	int iWeaponSlot = eItems_GetWeaponSlotByDefIndex(iDefIndex);
	if ((iWeaponSlot == CS_SLOT_KNIFE || iWeaponSlot == CS_SLOT_GRENADE) && GetTask(iClient) != ESCAPE_FROM_BOMB && GetTask(iClient) != ESCAPE_FROM_FLAMES)
		BotEquipBestWeapon(iClient, true);

	if (bIsEnemyVisible && GetEntityMoveType(iClient) != MOVETYPE_LADDER)
	{
		if (g_iPrevTarget[iClient] == -1)
			g_fCrouchTimestamp[iClient] = fNow + Math_GetRandomFloat(0.23, 0.25);
		fTargetDistance = GetVectorDistance(g_fBotOrigin[iClient], g_fTargetPos[iClient]);

		float fClientEyes[3], fClientAngles[3], fAimPunchAngle[3], fToAimSpot[3], fAimDir[3];
		GetClientEyePosition(iClient, fClientEyes);
		SubtractVectors(g_fTargetPos[iClient], fClientEyes, fToAimSpot);
		GetClientEyeAngles(iClient, fClientAngles);
		GetEntPropVector(iClient, Prop_Send, "m_aimPunchAngle", fAimPunchAngle);
		ScaleVector(fAimPunchAngle, g_cvRecoilScale.FloatValue);
		AddVectors(fClientAngles, fAimPunchAngle, fClientAngles);
		GetViewVector(fClientAngles, fAimDir);

		float fRangeToEnemy = NormalizeVector(fToAimSpot, fToAimSpot);
		float fOnTarget = GetVectorDotProduct(fToAimSpot, fAimDir);
		float fAimTolerance = Cosine(ArcTangent(32.0 / fRangeToEnemy));

		if (g_iPrevTarget[iClient] == -1 && fOnTarget > fAimTolerance)
			g_fCrouchTimestamp[iClient] = fNow + Math_GetRandomFloat(0.23, 0.25);

		if (IsRifleOrHeavy(iDefIndex) || IsSprayWeapon(iDefIndex))
		{
			bool bIsSpray = IsSprayWeapon(iDefIndex);

			if (fOnTarget > fAimTolerance && !bIsDucking && fTargetDistance < 2000.0 && !bIsSpray)
			{
				if (!evacuating)
					AutoStop(iClient, fVel, fAngles);
			}
			else if (fTargetDistance > 2000.0 && GetEntDataFloat(iClient, g_iFireWeaponOffset) == fNow)
			{
				if (!evacuating)
					AutoStop(iClient, fVel, fAngles);
			}
			if (!evacuating && fOnTarget > fAimTolerance && fTargetDistance < 2000.0)
			{
				iButtons &= ~IN_ATTACK;
				if (!bIsReloading && (fSpeed < 50.0 || bIsDucking || bIsSpray))
				{
					iButtons |= IN_ATTACK;
					SetEntDataFloat(iClient, g_iFireWeaponOffset, fNow);
				}
			}
		}
		else if (iDefIndex == DEFIDX_DEAGLE)
		{
			if (fNow - GetEntDataFloat(iClient, g_iFireWeaponOffset) < 0.15 && !bIsDucking && !bIsReloading)
			{
				if (!evacuating)
					AutoStop(iClient, fVel, fAngles);
			}
		}
		else if (iDefIndex == DEFIDX_AWP || iDefIndex == DEFIDX_SSG08)
		{
			if (fTargetDistance < 2750.0 && !bIsReloading && GetEntProp(iClient, Prop_Send, "m_bIsScoped") && fNow - g_fShootTimestamp[iClient] > 0.4 && GetClientAimTarget(iClient, true) == g_iTarget[iClient])
			{
				iButtons |= IN_ATTACK;
				SetEntDataFloat(iClient, g_iFireWeaponOffset, fNow);
			}
		}

		float fClientLoc[3];
		Array_Copy(g_fBotOrigin[iClient], fClientLoc, 3);
		fClientLoc[2] += HalfHumanHeight;
		if (!evacuating && fNow >= g_fCrouchTimestamp[iClient] && !GetEntProp(g_iActiveWeapon[iClient], Prop_Data, "m_bInReload") && IsPointVisible(fClientLoc, g_fTargetPos[iClient]) && fOnTarget > fAimTolerance && fTargetDistance < 2000.0 && IsRifleOrHeavy(iDefIndex))
			iButtons |= IN_DUCK;
	}

	g_iPrevTarget[iClient] = g_iTarget[iClient];
}

public void OnPlayerSpawn(Event eEvent, const char[] szName, bool bDontBroadcast)
{
    int iClient = GetClientOfUserId(eEvent.GetInt("userid"));
    if (!IsValidClient(iClient))
        return;

	ResetBotReaction(iClient, "spawn");
    DR_ResetClient(iClient);
    SetPlayerTeammateColor(iClient);

    if (!IsFakeClient(iClient))
        return;

	g_bSaveLocked[iClient] = false;
	g_fSaveConditionSince[iClient] = 0.0;
	ResetClientSaveTarget(iClient);
	ResetClientBombMove(iClient);
	g_fSaveLookAtDebugTime[iClient] = 0.0;

    if (g_bIsProBot[iClient])
    {
        Address pLocalProfile = view_as<Address>(GetEntData(iClient, g_iBotProfileOffset));
        //All these offsets are inside BotProfileManager::Init which has strings for every botprofile parameter
        StoreToAddress(pLocalProfile + view_as<Address>(104), view_as<int>(g_fLookAngleMaxAccel[iClient]), NumberType_Int32);
        StoreToAddress(pLocalProfile + view_as<Address>(116), view_as<int>(g_fLookAngleMaxAccel[iClient]), NumberType_Int32);
        StoreToAddress(pLocalProfile + view_as<Address>(84), view_as<int>(g_fReactionTime[iClient]), NumberType_Int32);
        StoreToAddress(pLocalProfile + view_as<Address>(4), view_as<int>(g_fAggression[iClient]), NumberType_Int32);
    }

    if (g_bUseUSP[iClient] && GetClientTeam(iClient) == CS_TEAM_CT)
    {
        char szWeapon[32];
        GetClientWeapon(iClient, szWeapon, sizeof(szWeapon));

        if (strcmp(szWeapon, "weapon_hkp2000") == 0)
            ReplaceWeapon(iClient, CS_SLOT_SECONDARY, "weapon_usp_silencer");
    }
}

public void OnPlayerTeam(Event eEvent, const char[] szName, bool bDontBroadcast)
{
	int iClient = GetClientOfUserId(eEvent.GetInt("userid"));
	if (!IsValidClient(iClient))
		return;

	ResetWeaponPickup(iClient);
	ClearDropClient(iClient);
	ClearClientLooseBombState(iClient);
	ResetClientBombTiming(iClient);
	g_TSiteTouches[iClient] = 0;
	ResetTCoordination(iClient);
	ResetBotReaction(iClient, "team_changed");
    DR_ResetClient(iClient);
	CreateTimer(0.2, Timer_RefreshPlayerResourceData, GetClientUserId(iClient));
}

public void OnClientDisconnect(int iClient)
{
    MD_Invalidate(iClient);
	g_TSiteTouches[iClient] = 0;
	ResetTCoordination(iClient);
	ResetWeaponPickup(iClient);
	ClearDropClient(iClient);
	ClearClientLooseBombState(iClient);
	ResetClientBombTiming(iClient);
	ResetBotReaction(iClient, "disconnect");
    DR_ResetClient(iClient, true);
	SetProfileRank(iClient, 0);
	g_iPlayerColor[iClient] = -1;
	g_bIsProBot[iClient] = false;
	g_fAttackDebugTime[iClient] = 0.0;
	g_bUseCZ75[iClient] = false;
	g_bUseUSP[iClient] = false;
	g_bUseM4A1S[iClient] = false;
	g_bDontSwitch[iClient] = false;
	g_bUncrouch[iClient] = false;
	g_iTarget[iClient] = -1;
	g_iPrevTarget[iClient] = -1;

	g_iActiveWeapon[iClient] = -1;
	g_fLookAngleMaxAccel[iClient] = 0.0;
	g_fReactionTime[iClient] = 0.0;
	g_fAggression[iClient] = 0.0;
	g_fShootTimestamp[iClient] = 0.0;
	g_fCrouchTimestamp[iClient] = 0.0;
	g_fSniperRetreatCooldown[iClient] = 0.0;
	g_fWeaponPickupCooldown[iClient] = 0.0;

	g_pCurrArea[iClient] = INVALID_NAV_AREA;
	ResetClientSaveTarget(iClient);
	ResetClientBombMove(iClient);
	g_szCrosshairCode[iClient][0] = '\0';
}

public void LoadSDK()
{
	GameData hConf = new GameData("botstuff.games");
	if (hConf == null)
		SetFailState("Failed to find botstuff.games game config.");

	g_pTheBots = SetupAddress(hConf, "TheBots");
	g_iLooseBombOffset = SetupOffset(hConf, "CCSBotManager::m_looseBomb");
	g_iEntityHandleOffset = SetupOffset(hConf, "CBaseEntity::m_RefEHandle");
	g_iMapBombRadiusOffset = SetupOffset(hConf, "CMapInfo::m_flBombRadius");
	g_iBotTargetSpotOffset = SetupOffset(hConf, "CCSBot::m_targetSpot");
	g_iBotNearbyEnemiesOffset = SetupOffset(hConf, "CCSBot::m_nearbyEnemyCount");
	g_iFireWeaponOffset = SetupOffset(hConf, "CCSBot::m_fireWeaponTimestamp");
	g_iEnemyVisibleOffset = SetupOffset(hConf, "CCSBot::m_isEnemyVisible");
	g_iBotProfileOffset = SetupOffset(hConf, "CCSBot::m_pLocalProfile");
	g_iBotSafeTimeOffset = SetupOffset(hConf, "CCSBot::m_safeTime");
	g_iBotEnemyOffset = SetupOffset(hConf, "CCSBot::m_enemy");
	g_iBotLookAtSpotStateOffset = SetupOffset(hConf, "CCSBot::m_lookAtSpotState");
	g_iBotMoraleOffset = SetupOffset(hConf, "CCSBot::m_morale");
	g_iBotTaskOffset = SetupOffset(hConf, "CCSBot::m_task");
	g_iBotDispositionOffset = SetupOffset(hConf, "CCSBot::m_disposition");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::MoveTo");
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Pointer);
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	if ((g_hBotMoveTo = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::MoveTo");

	StartPrepSDKCall(SDKCall_Entity);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CBaseAnimating::LookupBone");
	PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);
	PrepSDKCall_SetReturnInfo(SDKType_PlainOldData, SDKPass_Plain);
	if ((g_hLookupBone = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CBaseAnimating::LookupBone");

	StartPrepSDKCall(SDKCall_Entity);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CBaseAnimating::GetBonePosition");
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_ByRef, _, VENCODE_FLAG_COPYBACK);
	PrepSDKCall_AddParameter(SDKType_QAngle, SDKPass_ByRef, _, VENCODE_FLAG_COPYBACK);
	if ((g_hGetBonePosition = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CBaseAnimating::GetBonePosition");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::IsVisible");
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Pointer);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_CBaseEntity, SDKPass_Pointer, VDECODE_FLAG_ALLOWNULL);
	PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
	if ((g_hBotIsVisible = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::IsVisible");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::IsAtHidingSpot");
	PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
	if ((g_hBotIsHiding = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::IsAtHidingSpot");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::EquipBestWeapon");
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	if ((g_hBotEquipBestWeapon = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::EquipBestWeapon");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::SetLookAt");
	PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	if ((g_hBotSetLookAt = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::SetLookAt");

	StartPrepSDKCall(SDKCall_Raw);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "SetCrosshairCode");
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);
	if ((g_hSetCrosshairCode = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: SetCrosshairCode");

	StartPrepSDKCall(SDKCall_Player);
	if (!PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::Idle"))
		SetFailState("Missing signature: CCSBot::Idle");
	if ((g_hReevaluateNativeTaskCall = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::Idle");

	StartPrepSDKCall(SDKCall_Player);
	if (!PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSPlayer::GetPlayerMaxSpeed"))
		SetFailState("Missing signature: CCSPlayer::GetPlayerMaxSpeed");
	PrepSDKCall_SetReturnInfo(SDKType_Float, SDKPass_Plain);
	if ((g_hGetPlayerMaxSpeedCall = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSPlayer::GetPlayerMaxSpeed");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Virtual, "Weapon_Switch");
	PrepSDKCall_AddParameter(SDKType_CBaseEntity, SDKPass_Pointer, VDECODE_FLAG_ALLOWNULL);
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	if ((g_hSwitchWeaponCall = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: Weapon_Switch");

	StartPrepSDKCall(SDKCall_Raw);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CBotManager::IsLineBlockedBySmoke");
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Pointer);
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Pointer);
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
	if ((g_hIsLineBlockedBySmoke = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CBotManager::IsLineBlockedBySmoke");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSPlayer::AddAccount");
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_String, SDKPass_Pointer);
	if ((g_hAddMoney = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSPlayer::AddAccount");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::OnAudibleEvent");
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_CBasePlayer, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_PlainOldData, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Bool, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Vector, SDKPass_Pointer, VDECODE_FLAG_ALLOWNULL);
	if ((g_hOnAudibleEvent = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::OnAudibleEvent");

	StartPrepSDKCall(SDKCall_Player);
	PrepSDKCall_SetFromConf(hConf, SDKConf_Signature, "CCSBot::TryToRetreat");
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_AddParameter(SDKType_Float, SDKPass_Plain);
	PrepSDKCall_SetReturnInfo(SDKType_Bool, SDKPass_Plain);
	if ((g_hTryToRetreat = EndPrepSDKCall()) == null)
		SetFailState("Failed to create SDKCall: CCSBot::TryToRetreat");

	delete hConf;
}

public void LoadDetours()
{
	GameData hConf = new GameData("botstuff.games");
	if (hConf == null)
	{
		SetFailState("Failed to load botstuff.games gamedata.");
		return;
	}

	SetupDetour(hConf, "CCSBot::SetLookAt", Hook_Pre, CCSBot_SetLookAtLinux);
	g_C4MoveHook = SetupOptionalDetour(hConf, "CCSBot::MoveTo", Hook_Pre, CCSBot_MoveTo);
	SetupDetour(hConf, "CCSBot::PickNewAimSpot", Hook_Post, CCSBot_PickNewAimSpot);
	SetupDetour(hConf, "CCSBot::GetPartPosition", Hook_Pre, CCSBot_GetPartPosition);
	SetupDetour(hConf, "CCSBot::CanSeeLooseBomb", Hook_Post, CCSBot_CanSeeLooseBomb);
	SetupDetour(hConf, "BotReaction::BurstFollowup", Hook_Pre, BotReaction_ContinueBurst);

	delete hConf;
}

public int LookupBone(int iEntity, const char[] szName)
{
	return SDKCall(g_hLookupBone, iEntity, szName);
}

public void GetBonePosition(int iEntity, int iBone, float fOrigin[3], float fAngles[3])
{
	SDKCall(g_hGetBonePosition, iEntity, iBone, fOrigin, fAngles);
}

public void BotMoveTo(int iClient, float fOrigin[3], RouteType eRouteType)
{
	SDKCall(g_hBotMoveTo, iClient, fOrigin, eRouteType);
}

bool BotIsVisible(int iClient, float fPos[3], bool bTestFOV, int iIgnore = -1)
{
	return SDKCall(g_hBotIsVisible, iClient, fPos, bTestFOV, iIgnore);
}

public bool BotIsHiding(int iClient)
{
	return SDKCall(g_hBotIsHiding, iClient);
}

bool DR_ReevaluateNativeTask(int client)
{
    if (!DR_IsClient(client) || g_hReevaluateNativeTaskCall == null)
        return false;
    SDKCall(g_hReevaluateNativeTaskCall, client);
    return true;
}

public void BotEquipBestWeapon(int iClient, bool bMustEquip)
{
	SDKCall(g_hBotEquipBestWeapon, iClient, bMustEquip);
}

public void BotSetLookAt(int iClient, const char[] szDesc, const float fPos[3], PriorityType ePri, float fDuration, bool bClearIfClose, float fAngleTolerance, bool bAttack)
{
	SDKCall(g_hBotSetLookAt, iClient, szDesc, fPos, ePri, fDuration, bClearIfClose, fAngleTolerance, bAttack);
}

void BotOnAudibleEvent(int iBot, Event eEvent, int iPlayer, float fRange, PriorityType ePriority, bool bIsHostile, bool bIsFootstep = false, const float fActualOrigin[3] = NULL_VECTOR)
{
	SDKCall(g_hOnAudibleEvent, iBot, BB_GetGameEventAddress(eEvent), iPlayer, fRange, ePriority, bIsHostile, bIsFootstep, fActualOrigin);
}

public int BotGetEnemy(int iClient)
{
	return GetEntDataEnt2(iClient, g_iBotEnemyOffset);
}

public void SetCrosshairCode(Address pCCSPlayerResource, int iClient, const char[] szCode)
{
	SDKCall(g_hSetCrosshairCode, pCCSPlayerResource, iClient, szCode);
}

public void AddMoney(int iClient, int iAmount, bool bTrackChange, bool bItemBought, const char[] szItemName)
{
	SDKCall(g_hAddMoney, iClient, iAmount, bTrackChange, bItemBought, szItemName);
}

void SwitchWeapon(int iClient, int iWeapon)
{
	SDKCall(g_hSwitchWeaponCall, iClient, iWeapon, 0);
}

bool BotTryToRetreat(int iClient, float fMaxRange = 400.0, float fDuration = -1.0)
{
	return SDKCall(g_hTryToRetreat, iClient, fMaxRange, fDuration);
}

bool IsDefaultPistol(const char[] szWeapon)
{
	return strcmp(szWeapon, "weapon_hkp2000") == 0 || strcmp(szWeapon, "weapon_usp_silencer") == 0 || strcmp(szWeapon, "weapon_glock") == 0;
}

void BlockBotDisruptiveAltFire(int iDefIndex, int &iButtons)
{
	if (!(iButtons & IN_ATTACK2))
		return;

	switch (iDefIndex)
	{
		case DEFIDX_GLOCK, DEFIDX_FAMAS, DEFIDX_M4A1S, DEFIDX_USPS:
		{
			iButtons &= ~IN_ATTACK2;
		}
	}
}

bool IsBlockedOddPrimaryBuy(const char[] szWeapon)
{
	return strcmp(szWeapon, "negev") == 0 || strcmp(szWeapon, "m249") == 0 ||
	       strcmp(szWeapon, "scar20") == 0 || strcmp(szWeapon, "g3sg1") == 0 ||
	       strcmp(szWeapon, "aug") == 0 || strcmp(szWeapon, "sg556") == 0 ||
	       strcmp(szWeapon, "p90") == 0 || strcmp(szWeapon, "xm1014") == 0;
}

public int Sort_BotMoneyDesc(int iIndex1, int iIndex2, Handle hArray, Handle hHndl)
{
    int iEntry1[2], iEntry2[2];
    GetArrayArray(hArray, iIndex1, iEntry1, sizeof(iEntry1));
    GetArrayArray(hArray, iIndex2, iEntry2, sizeof(iEntry2));

    if (iEntry1[1] > iEntry2[1]) return -1;
    if (iEntry1[1] < iEntry2[1]) return 1;
    return 0;
}

bool IsTopBot(const char[] szName)
{
    for (int i = 0; i < sizeof(g_szTopBotNames); i++)
    {
        if (strcmp(szName, g_szTopBotNames[i]) == 0)
            return true;
    }
    return false;
}

bool IsLooseBombOnGround(int bomb)
{
	return IsValidEntity(bomb) && GetEntPropEnt(bomb, Prop_Send, "m_hOwnerEntity") == -1;
}

int FindLooseBomb()
{
	int bomb = -1;
	while ((bomb = FindEntityByClassname(bomb, "weapon_c4")) != -1)
		if (IsLooseBombOnGround(bomb))
			return bomb;
	return -1;
}

bool IsLooseBombDroppedByLiveT()
{
	int dropper = GetClientFromSerial(g_iLooseBombDropperSerial);
	return IsValidClient(dropper) && IsPlayerAlive(dropper) && GetClientTeam(dropper) == CS_TEAM_T;
}

bool ShouldSaveInsteadOfRetake(int iClient)
{
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return false;

	if (IsWarmupPeriod() || IsGet5SaveBlockedPhase())
		return false;

	int iTeam = GetClientTeam(iClient);
	bool timedBomb = g_bBombPlanted && DR_FormalRound() && g_bFreezetimeEnd && !DR_Paused();
	if (timedBomb && GetTask(iClient) == ESCAPE_FROM_FLAMES)
		return false;

	if (iTeam == CS_TEAM_CT)
	{
		if (g_bBombPlanted)
		{
			if (timedBomb)
			{
				int bomb = GetActivePlantedBomb();
				if (bomb != -1)
				{
					if (GetEntProp(iClient, Prop_Send, "m_bIsDefusing") && GetActiveCTDefuser(bomb) == iClient
						&& IsDefuseInTime(bomb))
						return false;
					if (g_bRetakeTooLate[iClient] && !IsBotReplayControlled(iClient)
						&& !IsSavingBotUnderDirectThreat(iClient) && !ShouldYieldToRetakeKit(iClient, bomb))
						return true;
				}
			}
			return IsCTCommittedToSave(iClient);
		}

		if (IsForceSaveEnabled())
			return true;

		return ShouldCTTeamSave();
	}

	if (TCoordPostPlantSaveBlocked(iClient))
		return IsForceSaveEnabled();

	if (iTeam == CS_TEAM_T && IsTCarryingC4NearBombsite(iClient))
	{
		g_bSaveLocked[iClient] = false;
		g_fSaveConditionSince[iClient] = 0.0;
		return false;
	}

	if (IsForceSaveEnabled())
		return true;

	if (g_bSaveLocked[iClient])
		return true;

	if (!ShouldStartSaveInsteadOfRetake(iClient))
	{
		g_fSaveConditionSince[iClient] = 0.0;
		return false;
	}

	float fNow = GetGameTime();
	if (g_fSaveConditionSince[iClient] <= 0.0)
	{
		g_fSaveConditionSince[iClient] = fNow;
		return false;
	}

	if ((fNow - g_fSaveConditionSince[iClient]) < RETAKE_SAVE_START_DELAY)
		return false;

	g_bSaveLocked[iClient] = true;
	return true;
}

bool IsForceSaveEnabled()
{
	return (g_cvForceSave != null && g_cvForceSave.BoolValue);
}

bool IsWarmupPeriod()
{
	return GameRules_GetProp("m_bWarmupPeriod") != 0;
}

bool IsGet5SaveBlockedPhase()
{
	if (GetFeatureStatus(FeatureType_Native, "Get5_GetGameState") != FeatureStatus_Available)
		return false;

	Get5State state = Get5_GetGameState();
	return state == Get5State_Warmup
		|| state == Get5State_KnifeRound
		|| state == Get5State_WaitingForKnifeRoundDecision;
}

bool IsBotMimicBlockedPhase()
{
	return IsWarmupPeriod() || IsGet5SaveBlockedPhase();
}

bool ShouldCTStrategicSaveRuntime()
{
	if (IsForceSaveEnabled())
		return true;

	return ShouldCTTeamSave();
}

bool IsCTStrategicSaveActive()
{
	if (IsForceSaveEnabled())
		return true;

	if (g_iAliveCountT <= 0)
		return false;

	return g_bCTSaveLocked;
}

bool ShouldCTTeamSave()
{
	if (g_iAliveCountT <= 0)
	{
		g_bCTSaveLocked = false;
		g_fCTSaveConditionSince = 0.0;
		return false;
	}

	if (g_bCTSaveLocked)
		return true;

	if (!ShouldStartCTTeamSave())
	{
		g_fCTSaveConditionSince = 0.0;
		return false;
	}

	float fNow = GetGameTime();
	if (g_fCTSaveConditionSince <= 0.0)
	{
		g_fCTSaveConditionSince = fNow;
		return false;
	}

	if ((fNow - g_fCTSaveConditionSince) < RETAKE_SAVE_START_DELAY)
		return false;

	g_bCTSaveLocked = true;
	return true;
}

static bool IsCTCommittedToSaveCore(int iClient, bool bStrategicSave)
{
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return false;

	if (GetClientTeam(iClient) != CS_TEAM_CT)
		return false;

	if (!g_bBombPlanted)
		return false;

	if (!bStrategicSave)
		return false;

	if (!!GetEntProp(iClient, Prop_Send, "m_bIsDefusing"))
		return false;

	if (IsSavingBotUnderDirectThreat(iClient))
		return false;

	float fBombDistance;
	if (!GetDistanceToPlantedBomb(iClient, fBombDistance))
		return false;

	if (fBombDistance <= CT_SAVE_COMMIT_DEFUSE_CANCEL_DISTANCE)
		return false;

	if (fBombDistance < CT_SAVE_COMMIT_MIN_BOMB_DISTANCE)
		return false;

	return true;
}

bool IsCTCommittedToSave(int iClient)
{
	return IsCTCommittedToSaveCore(iClient, ShouldCTStrategicSaveRuntime());
}

bool IsCTCommittedToSaveSnapshot(int iClient)
{
	return IsCTCommittedToSaveCore(iClient, IsCTStrategicSaveActive());
}

bool ShouldStartCTTeamSave()
{
	if (g_bHalftimeSwitch || g_bForceT || g_bForceCT)
		return false;

	if (g_iAliveCountCT <= 0 || g_iAliveCountT <= 0)
		return false;

	if (g_iAliveCountT - g_iAliveCountCT < 3)
		return false;

	return g_iAvgMoneyCT <= RETAKE_SAVE_MONEY_THRESHOLD;
}

bool IsSaveActiveForClient(int iClient)
{
	if (!IsValidClient(iClient) || !IsPlayerAlive(iClient) || !IsFakeClient(iClient))
		return false;

	int iTeam = GetClientTeam(iClient);
	if (iTeam == CS_TEAM_CT)
		return g_bCTSaveLocked;
	if (TCoordPostPlantSaveBlocked(iClient))
		return IsForceSaveEnabled();

	return g_bSaveLocked[iClient];
}

bool ShouldStartSaveInsteadOfRetake(int iClient)
{
	if (g_bHalftimeSwitch || g_bForceT || g_bForceCT)
		return false;

	int iTeam = GetClientTeam(iClient);
	int iOwnAlive, iEnemyAlive, iOwnAvgMoney;
	if (iTeam == CS_TEAM_T)
	{
		iOwnAlive = g_iAliveCountT;
		iEnemyAlive = g_iAliveCountCT;
		iOwnAvgMoney = g_iAvgMoneyT;
	}
	else if (iTeam == CS_TEAM_CT)
	{
		iOwnAlive = g_iAliveCountCT;
		iEnemyAlive = g_iAliveCountT;
		iOwnAvgMoney = g_iAvgMoneyCT;
	}
	else
	{
		return false;
	}

	if (iOwnAlive <= 0 || iEnemyAlive <= 0)
		return false;

	if (iEnemyAlive - iOwnAlive < 3)
		return false;

	if (iTeam == CS_TEAM_T && !g_bBombPlanted)
	{
		int iC4 = GetPlayerWeaponSlot(iClient, CS_SLOT_C4);
		if (IsValidEntity(iC4))
		{
			float fC4Pos[3];
			GetClientAbsOrigin(iClient, fC4Pos);
			if (GetVectorDistance(fC4Pos, g_fBombPos) <= RETAKE_SAVE_MIN_BOMB_DISTANCE)
				return false;
		}
	}

	return iOwnAvgMoney <= RETAKE_SAVE_MONEY_THRESHOLD;
}

void LogAttackStateDebug(int iClient, int iButtonsIn, int iButtonsAfterPreClear, int iButtonsAfterCombat,
	int iButtonsOut, DispositionType eDispositionBefore, int iDefIndex, bool bWeaponCovered, bool bEarlyReturn)
{
	if (g_cvAttackDebug.IntValue < 1)
		return;
	if (!g_bBombPlanted || GetClientTeam(iClient) != CS_TEAM_CT)
		return;

	bool bAtkIn = !!(iButtonsIn & IN_ATTACK);
	bool bAtkPreClear = !!(iButtonsAfterPreClear & IN_ATTACK);
	bool bAtkCombat = !!(iButtonsAfterCombat & IN_ATTACK);
	bool bAtkOut = !!(iButtonsOut & IN_ATTACK);
	if (!bAtkIn && !bAtkPreClear && !bAtkCombat && !bAtkOut)
		return;

	float fNow = GetGameTime();
	if (fNow < g_fAttackDebugTime[iClient])
		return;
	g_fAttackDebugTime[iClient] = fNow + 0.5;

	PrintToServer("[AtkDbg] cl=%d task=%d disp_pre=%d disp_post=%d vis=%d tgt=%d aim=%d def=%d cov=%d early=%d mimic=%d atk_in=%d atk_pc=%d atk_cb=%d atk_out=%d pos=%.0f,%.0f,%.0f",
		iClient, view_as<int>(GetTask(iClient)), eDispositionBefore, GetDisposition(iClient),
		!!GetEntData(iClient, g_iEnemyVisibleOffset), g_iTarget[iClient], GetClientAimTarget(iClient, true),
		iDefIndex, bWeaponCovered, bEarlyReturn, BotMimic_IsPlayerMimicing(iClient),
		bAtkIn, bAtkPreClear, bAtkCombat, bAtkOut, g_fTargetPos[iClient][0], g_fTargetPos[iClient][1], g_fTargetPos[iClient][2]);
}

void LogRetakeSaveDebug(int iClient)
{
	if (g_cvRetakeSaveDebug == null || g_cvRetakeSaveDebug.IntValue <= 0)
		return;

	int iTeam = GetClientTeam(iClient);
	if (iTeam != CS_TEAM_T && iTeam != CS_TEAM_CT)
		return;

	float fNow = GetGameTime();
	if (fNow < g_fRetakeSaveDebugTime[iClient])
		return;
	g_fRetakeSaveDebugTime[iClient] = fNow + 0.5;

	int iOwnAlive = (iTeam == CS_TEAM_T) ? g_iAliveCountT : g_iAliveCountCT;
	int iEnemyAlive = (iTeam == CS_TEAM_T) ? g_iAliveCountCT : g_iAliveCountT;
	int iOwnAvgMoney = (iTeam == CS_TEAM_T) ? g_iAvgMoneyT : g_iAvgMoneyCT;
	int iManDisadvantage = iEnemyAlive - iOwnAlive;
	bool bSaveActive = IsSaveActiveForClient(iClient) || IsForceSaveEnabled();
	if (!bSaveActive && g_cvRetakeSaveDebug.IntValue < 2)
		return;

	float fDangerPos[3];
	float fDistanceToDanger = -1.0;
	if (GetSaveDangerPosition(iClient, fDangerPos))
		fDistanceToDanger = GetVectorDistance(g_fBotOrigin[iClient], fDangerPos);

	bool bThreat = IsSavingBotUnderDirectThreat(iClient);
	bool bLocked = (iTeam == CS_TEAM_CT) ? g_bCTSaveLocked : g_bSaveLocked[iClient];
	TaskType eTask = GetTask(iClient);

	float fBombDistance = -1.0;
	if (iTeam == CS_TEAM_CT)
		GetDistanceToPlantedBomb(iClient, fBombDistance);

	bool bCTTeamSave = (iTeam == CS_TEAM_CT) ? IsCTStrategicSaveActive() : false;
	bool bCTCommittedSave = (iTeam == CS_TEAM_CT) ? IsCTCommittedToSaveSnapshot(iClient) : false;
	bool bDefusing = !!GetEntProp(iClient, Prop_Send, "m_bIsDefusing");

	PrintToServer("[BB SaveDebug] client=%N team=%d locked=%d active=%d ct_team_save=%d ct_commit=%d threat=%d task=%d disposition=%d defusing=%d own_alive=%d enemy_alive=%d disadvantage=%d avg_money=%d danger_dist=%.1f bomb_dist=%.1f", iClient, iTeam, bLocked, bSaveActive, bCTTeamSave, bCTCommittedSave, bThreat, view_as<int>(eTask), view_as<int>(GetDisposition(iClient)), bDefusing, iOwnAlive, iEnemyAlive, iManDisadvantage, iOwnAvgMoney, fDistanceToDanger, fBombDistance);
}

void LogCTCommittedSaveObjectiveBlock(int iClient, const char[] szHook, const char[] szReason)
{
	if (g_cvRetakeSaveDebug == null || g_cvRetakeSaveDebug.IntValue < 2)
		return;

	if (GetClientTeam(iClient) != CS_TEAM_CT)
		return;

	float fBombDistance = -1.0;
	GetDistanceToPlantedBomb(iClient, fBombDistance);

	PrintToServer("[BB CTSaveBlock] client=%N hook=%s reason=%s task=%d disposition=%d bomb_dist=%.1f defusing=%d threat=%d",
		iClient, szHook, szReason, view_as<int>(GetTask(iClient)), view_as<int>(GetDisposition(iClient)), fBombDistance, !!GetEntProp(iClient, Prop_Send, "m_bIsDefusing"), IsSavingBotUnderDirectThreat(iClient));
}

void LogSaveLookAtDebug(int iClient, const char[] szDesc, bool bBlocked)
{
	if (g_cvRetakeSaveDebug == null || g_cvRetakeSaveDebug.IntValue < 2)
		return;

	float fNow = GetGameTime();
	if (fNow < g_fSaveLookAtDebugTime[iClient])
		return;
	g_fSaveLookAtDebugTime[iClient] = fNow + 0.5;

	PrintToServer("[BB SaveLookAt] client=%N team=%d desc=\"%s\" objective_block=%d task=%d disposition=%d", iClient, GetClientTeam(iClient), szDesc, bBlocked, view_as<int>(GetTask(iClient)), view_as<int>(GetDisposition(iClient)));
}

bool ProcessRetakeSaveBehavior(int iClient, int &iButtons)
{
	bool bChanged = !!(iButtons & IN_USE);
	iButtons &= ~IN_USE;
    DR_StopClient(iClient, "save");
    DR_StopGrenade(iClient, "save");

	if (BotMimic_IsPlayerMimicing(iClient))
		BotMimic_StopPlayerMimic(iClient);

	SetDisposition(iClient, OPPORTUNITY_FIRE);
	BotEquipBestWeapon(iClient, true);

	if (g_bSaveSettled[iClient])
		return bChanged;

	if (IsSavingBotUnderDirectThreat(iClient))
		return bChanged;

	float fTarget[3];
	BotNavStatus status = GetSaveMoveTarget(iClient, fTarget);
	if (status == BotNav_Reachable)
	{
		float fNow = GetGameTime();
		if (fNow >= g_fSaveNextMoveAt[iClient] && GetVectorDistance(g_fBotOrigin[iClient], fTarget) > RETAKE_SAVE_TARGET_REACHED_DISTANCE)
		{
			g_bIssuingSaveMove[iClient] = true;
			BotMoveTo(iClient, fTarget, RETREAT_ROUTE);
			g_bIssuingSaveMove[iClient] = false;
			g_fSaveNextMoveAt[iClient] = fNow + RETAKE_SAVE_MOVE_INTERVAL;
		}
	}
	else if (status == BotNav_Unreachable && !g_bSaveSettled[iClient])
	{
		float fNow = GetGameTime();
		if (fNow >= g_fSaveNextMoveAt[iClient])
		{
			BotTryToRetreat(iClient);
			g_fSaveNextMoveAt[iClient] = fNow + RETAKE_SAVE_MOVE_INTERVAL;
		}
	}

	return bChanged;
}

bool IsSavingBotUnderDirectThreat(int iClient)
{
	if (GetEntData(iClient, g_iBotNearbyEnemiesOffset) > 0)
		return true;

	return false;
}

bool GetSaveDangerPosition(int iClient, float fDangerPos[3])
{
	if (g_bBombPlanted && GetClientTeam(iClient) == CS_TEAM_CT && GetPlantedBombPosition(fDangerPos))
		return true;

	if (!g_bBombPlanted && GetClientTeam(iClient) == CS_TEAM_T && GetNearestBombsitePosition(iClient, fDangerPos))
		return true;

	return GetLiveEnemyCenter(iClient, fDangerPos);
}

bool GetLiveEnemyCenter(int iClient, float fCenter[3])
{
	int iTeam = GetClientTeam(iClient);
	int iCount;
	fCenter[0] = 0.0;
	fCenter[1] = 0.0;
	fCenter[2] = 0.0;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsPlayerAlive(i) || GetClientTeam(i) == iTeam)
			continue;

		float fPos[3];
		GetClientAbsOrigin(i, fPos);
		AddVectors(fCenter, fPos, fCenter);
		iCount++;
	}

	if (iCount <= 0)
		return false;

	ScaleVector(fCenter, 1.0 / float(iCount));
	return true;
}

bool FindSaveTargetAwayFrom(const float fBotPos[3], const float fDangerPos[3], CNavArea start, float fTarget[3], float &distance)
{
	if (start == INVALID_NAV_AREA)
		return false;

	float fCurrentDangerDist = GetVectorDistance(fBotPos, fDangerPos);

	ArrayStack hAreas = NavMesh_CollectSurroundingAreas(start, RETAKE_SAVE_FAR_DISTANCE);
	if (hAreas == null)
		return false;

	float fBestDist = fCurrentDangerDist;
	bool bFound = false;

	while (!hAreas.Empty)
	{
		CNavArea pArea = hAreas.Pop();
		float fAreaCenter[3];
		if (!NavMeshArea_GetCenter(pArea, fAreaCenter))
			continue;

		float fDist = GetVectorDistance(fAreaCenter, fDangerPos);
		if (fDist > fBestDist)
		{
			fBestDist = fDist;
			distance = float(pArea.CostSoFar);
			Array_Copy(fAreaCenter, fTarget, 3);
			bFound = true;
		}
	}

	delete hAreas;
	return bFound;
}

BotNavStatus GetSaveMoveTarget(int iClient, float fTarget[3])
{
	if (g_bSaveSettled[iClient])
		return BotNav_Unreachable;

	float fDangerPos[3];
	if (!GetSaveDangerPosition(iClient, fDangerPos))
	{
		ResetClientSaveTarget(iClient);
		return BotNav_Unreachable;
	}

	float fNow = GetGameTime();

	if (g_bSaveTargetValid[iClient])
	{
		float fDistToTarget = GetVectorDistance(g_fBotOrigin[iClient], g_fSaveTarget[iClient]);

		if (fDistToTarget < g_fSaveLastProgressDist[iClient] - RETAKE_SAVE_PROGRESS_THRESHOLD)
		{
			g_fSaveLastProgressDist[iClient] = fDistToTarget;
			g_fSaveLastProgressTime[iClient] = fNow;
		}

		if (fDistToTarget > RETAKE_SAVE_TARGET_REACHED_DISTANCE && (fNow - g_fSaveLastProgressTime[iClient]) >= RETAKE_SAVE_REACH_TIMEOUT)
		{
			g_bSaveSettled[iClient] = true;
			return BotNav_Unreachable;
		}
	}

	bool bNeedRepath = !g_bSaveTargetValid[iClient] || fNow >= g_fSaveNextRepathAt[iClient];
	if (!bNeedRepath)
	{
		Array_Copy(g_fSaveTarget[iClient], fTarget, 3);
		return BotNav_Reachable;
	}

	int targetRef = g_bBombPlanted && GetClientTeam(iClient) == CS_TEAM_CT && GetActivePlantedBomb() != -1
		? g_iPlantedBombRef : 0;
	float distance;
	BotNavStatus status = RequestBotNavWork(iClient, BotNav_Save, targetRef, g_fBotOrigin[iClient], fDangerPos,
		g_fSaveTarget[iClient], distance);
	if (status != BotNav_Reachable)
	{
		if (status == BotNav_Unreachable)
			g_bSaveSettled[iClient] = true;
		return status;
	}

	g_bSaveTargetValid[iClient] = true;
	g_fSaveNextRepathAt[iClient] = fNow + RETAKE_SAVE_REPATH_INTERVAL;
	g_fSaveLastProgressDist[iClient] = GetVectorDistance(g_fBotOrigin[iClient], g_fSaveTarget[iClient]);
	g_fSaveLastProgressTime[iClient] = fNow;
	Array_Copy(g_fSaveTarget[iClient], fTarget, 3);
	return BotNav_Reachable;
}

void ResetClientSaveTarget(int iClient)
{
	if (iClient < 1 || iClient > MaxClients)
		return;

	CancelBotNavWork(iClient, BotNav_Save);
	g_bSaveTargetValid[iClient] = false;
	g_bSaveSettled[iClient] = false;
	g_fSaveNextRepathAt[iClient] = 0.0;
	g_fSaveNextMoveAt[iClient] = 0.0;
	g_fSaveLastProgressDist[iClient] = 0.0;
	g_fSaveLastProgressTime[iClient] = 0.0;
	g_fSaveTarget[iClient][0] = 0.0;
	g_fSaveTarget[iClient][1] = 0.0;
	g_fSaveTarget[iClient][2] = 0.0;
}

bool IsTCarryingC4NearBombsite(int iClient)
{
	if (!g_bIsBombScenario || g_bBombPlanted || GetClientTeam(iClient) != CS_TEAM_T)
		return false;

	int iC4 = GetPlayerWeaponSlot(iClient, CS_SLOT_C4);
	if (iC4 == -1)
		return false;

	if (GetTask(iClient) != PLANT_BOMB)
		return false;

	float fBombPos[3];
	if (!GetNearestBombsitePosition(iClient, fBombPos))
		return false;

	float fClientPos[3];
	GetClientAbsOrigin(iClient, fClientPos);
	return GetVectorDistance(fClientPos, fBombPos) <= RETAKE_SAVE_PLANT_DISTANCE;
}

bool ProcessBombGuardClearBehavior(int iClient, int &iButtons)
{
	int iThreat;
	float fThreatPos[3];
	float fC4Pos[3];
	if (!GetBombGuardThreat(iClient, iThreat, fThreatPos, fC4Pos))
		return false;

	TaskType eTask = GetTask(iClient);
	float fDistanceToC4 = GetVectorDistance(g_fBotOrigin[iClient], fC4Pos);
	bool bDefuseCommitted = (eTask == DEFUSE_BOMB || GetEntProp(iClient, Prop_Send, "m_bIsDefusing") != 0 || fDistanceToC4 <= BOMB_GUARD_CLEAR_RADIUS);
	if (!bDefuseCommitted)
		return false;

	if (DR_FormalRound())
	{
		int bomb = GetActivePlantedBomb();
		if (!C4MovementReady() || (bomb != -1 && GetActiveCTDefuser(bomb) == iClient && IsDefuseInTime(bomb)))
			return false;
	}
	else
		iButtons &= ~IN_USE;
	ClearBombGuardThreat(iClient, iThreat, fThreatPos);
	return true;
}

int ReadC4VisibleEnemy(int client, float pos[3])
{
	if (!DR_VisibleEnemy(client))
		return -1;

	int enemy = BotGetEnemy(client);
	GetClientAbsOrigin(enemy, pos);
	float eyes[3], look[3];
	GetClientEyePosition(client, eyes);
	Array_Copy(pos, look, 3);
	look[2] += HalfHumanHeight;
	return IsPointVisible(eyes, look) ? enemy : -1;
}

bool HasActionableGuardThreat(int client, int &enemy, float pos[3])
{
	enemy = -1;
	if (!g_bBombPlanted || GetClientTeam(client) != CS_TEAM_CT)
		return false;

	enemy = ReadC4VisibleEnemy(client, pos);
	return enemy != -1 && GetVectorDistance(pos, g_fBombPos) <= BOMB_GUARD_CLEAR_RADIUS;
}

bool GetBombGuardThreat(int iClient, int &iThreat, float fThreatPos[3], float fC4Pos[3])
{
	iThreat = -1;
	if (!g_bBombPlanted || GetClientTeam(iClient) != CS_TEAM_CT)
		return false;

	if (GetTask(iClient) == ESCAPE_FROM_BOMB || GetTask(iClient) == ESCAPE_FROM_FLAMES)
		return false;

	if (!GetPlantedBombPosition(fC4Pos))
		return false;

	if (DR_FormalRound())
		return HasActionableGuardThreat(iClient, iThreat, fThreatPos);

	iThreat = FindTerroristNearPlantedBomb(fC4Pos, BOMB_GUARD_CLEAR_RADIUS, fThreatPos);
	return iThreat != -1;
}

void ClearBombGuardThreat(int iClient, int iThreat, const float fThreatPos[3])
{
	if (!IsValidClient(iThreat) || !IsPlayerAlive(iThreat))
		return;

	float fLookPos[3];
	Array_Copy(fThreatPos, fLookPos, 3);
	fLookPos[2] += HalfHumanHeight;

	float fEyePos[3];
	GetClientEyePosition(iClient, fEyePos);
	bool bCanSee = IsPointVisible(fEyePos, fLookPos);

	if (bCanSee)
	{
		SetDisposition(iClient, ENGAGE_AND_INVESTIGATE);
		BotEquipBestWeapon(iClient, true);
		BotSetLookAt(iClient, "Clear bomb guard", fLookPos, PRIORITY_HIGH, 0.5, false, 20.0, true);
	}
	else if (!DR_FormalRound() && GetVectorDistance(g_fBotOrigin[iClient], fThreatPos) > 150.0)
	{
		float fMovePos[3];
		Array_Copy(fThreatPos, fMovePos, 3);
		BotMoveTo(iClient, fMovePos, FASTEST_ROUTE);
	}
}

bool GetPlantedBombPosition(float fC4Pos[3])
{
	if (!g_bBombPlanted)
		return false;

	Array_Copy(g_fBombPos, fC4Pos, 3);
	return true;
}

bool GetDistanceToPlantedBomb(int iClient, float &fDistance)
{
	float fC4Pos[3];
	if (!GetPlantedBombPosition(fC4Pos))
		return false;

	float fClientPos[3];
	GetClientAbsOrigin(iClient, fClientPos);
	fDistance = GetVectorDistance(fClientPos, fC4Pos);
	return true;
}

bool GetNearestBombsitePosition(int iClient, float fBombPos[3])
{
	if (g_iBombsiteCount <= 0)
		return false;

	float fClientPos[3];
	GetClientAbsOrigin(iClient, fClientPos);

	float fBestDistance = -1.0;
	int iBest = -1;
	for (int i = 0; i < g_iBombsiteCount; i++)
	{
		float fDistance = GetVectorDistance(fClientPos, g_fBombsitePositions[i]);
		if (iBest == -1 || fDistance < fBestDistance)
		{
			fBestDistance = fDistance;
			iBest = i;
		}
	}

	Array_Copy(g_fBombsitePositions[iBest], fBombPos, 3);
	return true;
}

int FindTerroristNearPlantedBomb(const float fC4Pos[3], float fRange, float fThreatPos[3])
{
	int iBestThreat = -1;
	float fBestDistance = fRange;
	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsPlayerAlive(i) || GetClientTeam(i) != CS_TEAM_T)
			continue;

		float fPos[3];
		GetClientAbsOrigin(i, fPos);
		float fDistance = GetVectorDistance(fPos, fC4Pos);
		if (fDistance < fBestDistance)
		{
			fBestDistance = fDistance;
			iBestThreat = i;
			Array_Copy(fPos, fThreatPos, 3);
		}
	}
	return iBestThreat;
}

bool GetUnownedWeaponPosition(int weapon, float position[3])
{
	if (!IsValidEntity(weapon) || GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != -1)
		return false;

	GetEntPropVector(weapon, Prop_Send, "m_vecOrigin", position);
	return GetVectorLength(position, true) > 0.0;
}

bool IsDroppedWeaponAccessible(float eyes[3], float position[3])
{
	return IsPointVisible(eyes, position)
		&& NavMesh_GetNearestArea(position, false, 50.0, false, true) != INVALID_NAV_AREA;
}

public int CompareWeaponPickupCandidates(int first, int second, Handle array, Handle data)
{
	ArrayList candidates = view_as<ArrayList>(array);
	WeaponPickupCandidate a, b;
	candidates.GetArray(first, a);
	candidates.GetArray(second, b);
	if (a.distanceSquared < b.distanceSquared)
		return -1;
	if (a.distanceSquared > b.distanceSquared)
		return 1;
	return a.order - b.order;
}

ArrayList CollectWeaponPickupCandidates(const char[] classname, const float origin[3])
{
	ArrayList weapons = GetGroundWeaponCandidates();
	ArrayList candidates = null;
	GroundWeaponCandidate weapon;
	WeaponPickupCandidate candidate;
	float position[3];
	for (int i = 0; i < weapons.Length; i++)
	{
		weapons.GetArray(i, weapon);
		if (StrEqual(classname, weapon.classname) && GetUnownedWeaponPosition(EntRefToEntIndex(weapon.entRef), position))
		{
			if (candidates == null)
				candidates = new ArrayList(sizeof(WeaponPickupCandidate));
			candidate.entRef = weapon.entRef;
			candidate.distanceSquared = GetVectorDistance(origin, position, true);
			candidate.order = i;
			candidates.PushArray(candidate);
		}
	}
	if (candidates != null)
		SortADTArrayCustom(candidates, CompareWeaponPickupCandidates);
	return candidates;
}

BotNavStatus TryPickupCandidate(int client, int ref, int slot, int current, float eyes[3], float origin[3])
{
	int weapon = EntRefToEntIndex(ref);
	float location[3], target[3], distance;
	if (!GetUnownedWeaponPosition(weapon, location) || DropReservationOwner(weapon) != 0)
	{
		CancelBotNavWork(client, BotNav_WeaponPickup);
		return BotNav_Unreachable;
	}

	BotNavStatus status;
	if (!ReadBotNavWork(client, BotNav_WeaponPickup, ref, origin, location, target, distance, status))
	{
		if (!IsDroppedWeaponAccessible(eyes, location))
		{
			CancelBotNavWork(client, BotNav_WeaponPickup);
			return BotNav_Unreachable;
		}
		QueueBotNavWork(client, BotNav_WeaponPickup, ref, location);
		return BotNav_Pending;
	}
	if (status != BotNav_Reachable)
		return status;
	if (!CanPursueWeaponPickup(client) || GetPlayerWeaponSlot(client, slot) != current
		|| !IsDroppedWeaponAccessible(eyes, location))
		return BotNav_Unreachable;

	BotMoveTo(client, location, FASTEST_ROUTE);
	if (GetVectorDistance(origin, location) < 50.0 && IsValidEntity(current)
		&& GetPlayerWeaponSlot(client, slot) == current)
		CS_DropWeapon(client, current, false);
	return BotNav_Reachable;
}

BotNavStatus TryPickupWeapon(int client, const char[] classname, const int[] skipList, int skipCount,
	int slot, float eyes[3], float origin[3], int &selectedRef)
{
	int current = GetPlayerWeaponSlot(client, slot);
	if (IsValidEntity(current))
	{
		int definition = GetEntProp(current, Prop_Send, "m_iItemDefinitionIndex");
		for (int i = 0; i < skipCount && skipList[i] != 0; i++)
			if (definition == skipList[i])
				return BotNav_Unreachable;
	}

	if (g_iWeaponPickupRef[client] != 0)
	{
		selectedRef = g_iWeaponPickupRef[client];
		return TryPickupCandidate(client, selectedRef, slot, current, eyes, origin);
	}

	if (g_WeaponPickupCandidates[client] == null)
		g_WeaponPickupCandidates[client] = CollectWeaponPickupCandidates(classname, origin);
	ArrayList candidates = g_WeaponPickupCandidates[client];
	if (candidates == null)
		return BotNav_Unreachable;

	WeaponPickupCandidate candidate;
	while (g_iWeaponPickupCursor[client] < candidates.Length)
	{
		candidates.GetArray(g_iWeaponPickupCursor[client], candidate);
		BotNavStatus status = TryPickupCandidate(client, candidate.entRef, slot, current, eyes, origin);
		if (status != BotNav_Unreachable)
		{
			selectedRef = candidate.entRef;
			return status;
		}
		g_iWeaponPickupCursor[client]++;
	}
	return BotNav_Unreachable;
}

stock void SetupDetour(GameData hGameData, const char[] szConf, HookMode eMode, DHookCallback hCallback)
{
	DynamicDetour hDetour = DynamicDetour.FromConf(hGameData, szConf);
	if (hDetour == null || !hDetour.Enable(eMode, hCallback))
		SetFailState("Failed to setup detour for %s", szConf);
	delete hDetour;
}

stock bool SetupOptionalDetour(GameData hGameData, const char[] szConf, HookMode eMode, DHookCallback hCallback)
{
	DynamicDetour hDetour = DynamicDetour.FromConf(hGameData, szConf);
	if (hDetour == null)
	{
		LogError("Optional detour %s is unavailable; related behavior will degrade gracefully.", szConf);
		return false;
	}

	if (!hDetour.Enable(eMode, hCallback))
	{
		LogError("Optional detour %s failed to enable; related behavior will degrade gracefully.", szConf);
		delete hDetour;
		return false;
	}

	delete hDetour;
	return true;
}

stock int SetupOffset(GameData hGameConfig, const char[] szName)
{
	int iOffset = hGameConfig.GetOffset(szName);
	if (iOffset == -1)
		SetFailState("Failed to get %s offset.", szName);
	return iOffset;
}

stock Address SetupAddress(GameData hGameConfig, const char[] szName)
{
	Address pAddr = hGameConfig.GetAddress(szName);
	if (!pAddr)
		SetFailState("Failed to get %s address.", szName);
	return pAddr;
}

stock int GetClientFromAddress(Address pEntity)
{
	if (pEntity == Address_Null)
		return -1;

	for (int i = 1; i <= MaxClients; i++)
	{
		if (IsValidClient(i) && GetEntityAddress(i) == pEntity)
			return i;
	}

	return -1;
}

int GetFriendsWithPrimary(int iClient)
{
	int iCount = 0;
	int iTeam = GetClientTeam(iClient);

	for (int i = 1; i <= MaxClients; i++)
	{
		if (i == iClient || !IsValidClient(i))
			continue;

		if (GetClientTeam(i) != iTeam)
			continue;

		if (IsValidEntity(GetPlayerWeaponSlot(i, CS_SLOT_PRIMARY)))
			iCount++;
	}

	return iCount;
}

stock int ReplaceWeapon(int iClient, int iSlot, const char[] szClass, bool bHandleMoney = false)
{
	if (bHandleMoney)
	{
		char szAlias[64];
		strcopy(szAlias, sizeof(szAlias), szClass);
		ReplaceString(szAlias, sizeof(szAlias), "weapon_", "");
		CSWeaponID eWeaponID = CS_AliasToWeaponID(szAlias);
		if (eWeaponID != CSWeapon_NONE)
		{
			int iPrice = CS_GetWeaponPrice(iClient, eWeaponID);
			AddMoney(iClient, -iPrice, true, true, szClass);
		}
	}

	int iWeapon = GetPlayerWeaponSlot(iClient, iSlot);

	if (IsValidEntity(iWeapon))
	{
		if (GetEntPropEnt(iWeapon, Prop_Send, "m_hOwnerEntity") != iClient)
			SetEntPropEnt(iWeapon, Prop_Send, "m_hOwnerEntity", iClient);

		CS_DropWeapon(iClient, iWeapon, false, true);
		AcceptEntityInput(iWeapon, "Kill");
	}

	iWeapon = GivePlayerItem(iClient, szClass);

	if (IsValidEntity(iWeapon))
		EquipPlayerWeapon(iClient, iWeapon);

	return iWeapon;
}

bool IsPlayerReloading(int iClient)
{
	if (!IsValidEntity(g_iActiveWeapon[iClient]))
		return false;

	if (GetEntProp(g_iActiveWeapon[iClient], Prop_Data, "m_bInReload"))
		return true;

	if (GetEntProp(g_iActiveWeapon[iClient], Prop_Data, "m_iClip1") == 0)
		return true;

	if (GetEntPropFloat(g_iActiveWeapon[iClient], Prop_Send, "m_flNextPrimaryAttack") > GetGameTime())
		return true;

	return false;
}

void DeliverDrop(int donor, int receiver, int weapon)
{
	BindDropClaim(g_DropDelivery[receiver], receiver, weapon);
	CS_DropWeapon(donor, weapon, true);

	if (IsValidEntity(GetPlayerWeaponSlot(receiver, CS_SLOT_PRIMARY)))
		ConfirmDropReceipt(receiver);
	else if (!IsValidEntity(weapon) || GetEntPropEnt(weapon, Prop_Send, "m_hOwnerEntity") != -1)
		g_DropDelivery[receiver].weaponRef = 0;
}

bool CanExecuteDropOrder(int donor)
{
	int primary = GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY);
	if (!IsValidEntity(primary) || EntIndexToEntRef(primary) != g_DropOrder[donor].primaryRef
		|| !GetEntProp(donor, Prop_Send, "m_bInBuyZone"))
		return false;

	return (g_DropOrder[donor].cheap || !IsTeamEcoRound(g_DropOrder[donor].team))
		&& GetEntProp(donor, Prop_Send, "m_iAccount") >= CS_GetWeaponPrice(donor, g_DropOrder[donor].purchase);
}

void ProcessDropOrder(int donor)
{
	if (DR_Paused() || g_iPurchasedDropRef[donor] != 0)
		return;

	int receiver = GetDropReceiver(donor);
	if (!receiver)
	{
		g_DropOrder[donor].receiverSerial = 0;
		return;
	}
	if (IsValidEntity(GetPlayerWeaponSlot(receiver, CS_SLOT_PRIMARY)))
	{
		ConfirmDropReceipt(receiver);
		return;
	}
	if (!GetEntProp(receiver, Prop_Send, "m_bInBuyZone") || GetEntProp(receiver, Prop_Send, "m_iAccount") >= 3000
		|| !CanExecuteDropOrder(donor))
	{
		g_DropOrder[donor].receiverSerial = 0;
		return;
	}
	if (view_as<LookAtSpotState>(GetEntData(donor, g_iBotLookAtSpotStateOffset)) != LOOK_AT_SPOT)
		return;

	int floorWeapon = FindNearbyDropForReceiver(receiver, true);
	if (floorWeapon != -1)
	{
		BindDropClaim(g_DropDelivery[receiver], receiver, floorWeapon);
		g_DropOrder[donor].receiverSerial = 0;
		return;
	}

	int original = GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY);
	if (!g_DropOrder[donor].cheap)
	{
		DeliverDrop(donor, receiver, original);
		if (GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY) != original)
			FakeClientCommand(donor, "buy %s", g_szPreviousBuy[donor]);
		g_DropOrder[donor].receiverSerial = 0;
		return;
	}

	BindDropClaim(g_DropRecovery[donor], donor, original);
	g_bBuyingCheapDrop[donor] = true;
	FakeClientCommand(donor, "buy %s", g_szPreviousBuy[donor]);
	g_bBuyingCheapDrop[donor] = false;
	int bought = GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY);
	if (IsValidEntity(bought) && bought != original
		&& CS_ItemDefIndexToID(GetEntProp(bought, Prop_Send, "m_iItemDefinitionIndex")) == g_DropOrder[donor].purchase)
	{
		g_iPurchasedDropRef[donor] = EntIndexToEntRef(bought);
		RequestFrame(TossCheapDrop, GetClientSerial(donor));
		return;
	}
	g_DropOrder[donor].receiverSerial = 0;
}

public void TossCheapDrop(int serial)
{
	int donor = GetClientFromSerial(serial);
	if (!IsValidClient(donor) || g_DropOrder[donor].receiverSerial == 0 || g_iPurchasedDropRef[donor] == 0)
		return;

	int receiver = GetDropReceiver(donor);
	if (receiver && IsValidEntity(GetPlayerWeaponSlot(receiver, CS_SLOT_PRIMARY)))
	{
		ConfirmDropReceipt(receiver);
		return;
	}

	int bought = EntRefToEntIndex(g_iPurchasedDropRef[donor]);
	if (receiver && !g_bFreezetimeEnd && !DR_Paused()
		&& IsValidEntity(bought) && GetPlayerWeaponSlot(donor, CS_SLOT_PRIMARY) == bought)
		DeliverDrop(donor, receiver, bought);

	g_DropOrder[donor].receiverSerial = 0;
}

public void BeginQuickSwitch(int iUserId)
{
    int iClient = GetClientOfUserId(iUserId);
    if (!IsValidClient(iClient))
        return;

    SwitchWeapon(iClient, GetPlayerWeaponSlot(iClient, CS_SLOT_KNIFE));
    RequestFrame(FinishQuickSwitch, iUserId);
}

public void FinishQuickSwitch(int iUserId)
{
	int iClient = GetClientOfUserId(iUserId);

	if (!IsValidClient(iClient))
		return;

	SwitchWeapon(iClient, GetPlayerWeaponSlot(iClient, CS_SLOT_PRIMARY));
}

public Action Timer_AvoidSelfFlash(Handle hTimer, any iUserId)
{
    int iClient = GetClientOfUserId(iUserId);
    if (!IsValidClient(iClient) || !IsPlayerAlive(iClient))
		return Plugin_Stop;

	float fEyePos[3], fEyeAngles[3], fForward[3], fAway[3];
	GetClientEyePosition(iClient, fEyePos);
	GetClientEyeAngles(iClient, fEyeAngles);

	fEyeAngles[1] += (Math_GetRandomFloat(-1.0, 1.0) < 0.0) ? -120.0 : 120.0;
	GetAngleVectors(fEyeAngles, fForward, NULL_VECTOR, NULL_VECTOR);

	fAway[0] = fEyePos[0] + fForward[0] * 1000.0;
	fAway[1] = fEyePos[1] + fForward[1] * 1000.0;
	fAway[2] = fEyePos[2] + fForward[2] * 1000.0;

	BotSetLookAt(iClient, "Avoid Flashbang", fAway, PRIORITY_UNINTERRUPTABLE, 1.5, false, 5.0, false);
	return Plugin_Stop;
}

public Action Timer_EnableSwitch(Handle hTimer, any iUserId)
{
	int iClient = GetClientOfUserId(iUserId);

	if (IsValidClient(iClient))
		g_bDontSwitch[iClient] = false;

	return Plugin_Stop;
}

public void SelectBestTargetPos(int iClient, float fTargetPos[3])
{
	if (!IsValidClient(g_iTarget[iClient]) || !IsPlayerAlive(g_iTarget[iClient]))
		return;

	int iHeadBone = LookupBone(g_iTarget[iClient], "head_0");
	int iSpineBone = LookupBone(g_iTarget[iClient], "spine_3");
	if (iHeadBone < 0 || iSpineBone < 0)
		return;

	bool bShootSpine;
	float fHead[3], fBody[3], fBad[3];
	GetBonePosition(g_iTarget[iClient], iHeadBone, fHead, fBad);
	GetBonePosition(g_iTarget[iClient], iSpineBone, fBody, fBad);

	fHead[2] += 4.0;

	bool bHeadVisible = BotIsVisible(iClient, fHead, false, -1);
	bool bBodyVisible = bHeadVisible && BotIsVisible(iClient, fBody, false, -1);

	if (bHeadVisible)
	{
		if (bBodyVisible)
		{
			if (!IsValidEntity(g_iActiveWeapon[iClient]))
				return;

			int iDefIndex = GetEntProp(g_iActiveWeapon[iClient], Prop_Send, "m_iItemDefinitionIndex");

			switch (iDefIndex)
			{
				case DEFIDX_AK47, DEFIDX_AUG, DEFIDX_FAMAS, DEFIDX_GALIL, DEFIDX_M249, DEFIDX_M4A4, DEFIDX_MAC10, DEFIDX_P90, DEFIDX_MP5SD, DEFIDX_UMP45, DEFIDX_XM1014, DEFIDX_BIZON, DEFIDX_MAG7, DEFIDX_NEGEV, DEFIDX_SAWEDOFF, DEFIDX_MP7, DEFIDX_MP9, DEFIDX_NOVA, DEFIDX_SG556, DEFIDX_M4A1S:
				{
					float fTargetDistance = GetVectorDistance(g_fBotOrigin[iClient], fHead);
					if (IsItMyChance(70.0) && fTargetDistance < 2000.0)
						bShootSpine = true;
				}
				case DEFIDX_AWP, DEFIDX_G3SG1, DEFIDX_SCAR20:
				{
					bShootSpine = true;
				}
			}
		}
	}
	else
	{
		// Head wasn't visible, check other bones.
		for (int b = 0; b < sizeof(g_szBoneNames); b++)
		{
			int iBone = LookupBone(g_iTarget[iClient], g_szBoneNames[b]);
			if (iBone < 0)
				continue;

			GetBonePosition(g_iTarget[iClient], iBone, fHead, fBad);

			if (BotIsVisible(iClient, fHead, false, -1))
				break;
			else
				fHead[2] = 0.0;
		}
	}

	if (bShootSpine)
		Array_Copy(fBody, fTargetPos, 3);
	else
		Array_Copy(fHead, fTargetPos, 3);
}

stock void GetViewVector(const float fVecAngle[3], float fOutPut[3])
{
    fOutPut[0] = Cosine(fVecAngle[1] * FLOAT_PI / 180.0);
    fOutPut[1] = Sine(fVecAngle[1] * FLOAT_PI / 180.0);
    fOutPut[2] = -Sine(fVecAngle[0] * FLOAT_PI / 180.0);
}

stock bool IsPointVisible(float fStart[3], float fEnd[3])
{
    TR_TraceRayFilter(fStart, fEnd, MASK_VISIBLE_AND_NPCS, RayType_EndPoint, TraceEntityFilterStuff);
    return TR_GetFraction() >= 0.9;
}

public bool TraceEntityFilterStuff(int iEntity, int iMask)
{
    return iEntity > MaxClients;
}

stock bool LineGoesThroughSmoke(const float fFrom[3], const float fTo[3])
{
    return SDKCall(g_hIsLineBlockedBySmoke, g_pTheBots, fFrom, fTo, 1.0);
}

stock bool IsRifleOrHeavy(int iDefIndex)
{
	switch (iDefIndex)
	{
		case DEFIDX_AK47, DEFIDX_AUG, DEFIDX_FAMAS, DEFIDX_GALIL, DEFIDX_M249, DEFIDX_M4A4, DEFIDX_NEGEV, DEFIDX_SG556, DEFIDX_M4A1S:
			return true;
	}
	return false;
}

stock bool IsSprayWeapon(int iDefIndex)
{
	switch (iDefIndex)
	{
		case DEFIDX_MAC10, DEFIDX_P90, DEFIDX_MP5SD, DEFIDX_UMP45, DEFIDX_XM1014, DEFIDX_BIZON, DEFIDX_MP7, DEFIDX_MP9:
			return true;
	}
	return false;
}

stock bool IsPluginFireCoveredWeapon(int iDefIndex)
{
	return IsRifleOrHeavy(iDefIndex) || IsSprayWeapon(iDefIndex);
}

int GetTeamAverageMoney(int iTeam)
{
	int iTotal, iCount;
	for (int i = 1; i <= MaxClients; i++)
	{
		if (!IsValidClient(i) || !IsPlayerAlive(i) || GetClientTeam(i) != iTeam)
			continue;

		iTotal += GetEntProp(i, Prop_Send, "m_iAccount");
		iCount++;
	}
	return iCount > 0 ? iTotal / iCount : 0;
}

stock bool IsSafe(int iClient)
{
	return IsFakeClient(iClient) && (GetGameTime() - g_fFreezeTimeEnd) < GetEntDataFloat(iClient, g_iBotSafeTimeOffset);
}

stock TaskType GetTask(int iClient)
{
    return IsFakeClient(iClient) ? view_as<TaskType>(GetEntData(iClient, g_iBotTaskOffset)) : view_as<TaskType>(-1);
}

stock DispositionType GetDisposition(int iClient)
{
    return IsFakeClient(iClient) ? view_as<DispositionType>(GetEntData(iClient, g_iBotDispositionOffset)) : view_as<DispositionType>(-1);
}

stock void SetDisposition(int iClient, DispositionType eDisposition)
{
	if(!IsFakeClient(iClient))
		return;

	SetEntData(iClient, g_iBotDispositionOffset, eDisposition);
}

bool GetHumanTeammateColorKey(int iClient, char[] szKey, int iSize)
{
	if (IsFakeClient(iClient))
		return false;

	if (!GetClientAuthId(iClient, AuthId_Steam2, szKey, iSize, true))
		return false;

	if (szKey[0] == '\0' || StrEqual(szKey, "BOT") || StrEqual(szKey, "STEAM_ID_PENDING"))
		return false;

	return true;
}

bool IsTeammateColorInUse(int iTeam, int iColor, int iIgnoreClient)
{
	for (int iOther = 1; iOther <= MaxClients; iOther++)
	{
		if (iOther == iIgnoreClient || !IsValidClient(iOther))
			continue;

		if (GetClientTeam(iOther) == iTeam && g_iPlayerColor[iOther] == iColor)
			return true;
	}

	return false;
}

int FindAvailableTeammateColor(int iTeam, int iClient)
{
	int iAvailableColors[TEAMMATE_COLOR_COUNT];
	int iAvailableCount = 0;

	for (int iColor = 0; iColor < TEAMMATE_COLOR_COUNT; iColor++)
	{
		if (!IsTeammateColorInUse(iTeam, iColor, iClient))
		{
			iAvailableColors[iAvailableCount] = iColor;
			iAvailableCount++;
		}
	}

	if (iAvailableCount == 0)
		return -1;

	return iAvailableColors[Math_GetRandomInt(0, iAvailableCount - 1)];
}

bool EnsurePlayerTeammateColor(int iClient, int iTeam)
{
	int iColor = g_iPlayerColor[iClient];
	if (iColor >= 0 && iColor < TEAMMATE_COLOR_COUNT && !IsTeammateColorInUse(iTeam, iColor, iClient))
		return true;

	g_iPlayerColor[iClient] = -1;

	char szKey[32];
	bool bHasHumanKey = GetHumanTeammateColorKey(iClient, szKey, sizeof(szKey));

	if (!IsFakeClient(iClient) && !bHasHumanKey)
		return false;

	if (bHasHumanKey && g_smHumanTeammateColors.GetValue(szKey, iColor)
		&& iColor >= 0 && iColor < TEAMMATE_COLOR_COUNT
		&& !IsTeammateColorInUse(iTeam, iColor, iClient))
	{
		g_iPlayerColor[iClient] = iColor;
		return true;
	}

	iColor = FindAvailableTeammateColor(iTeam, iClient);
	if (iColor == -1)
		return false;

	g_iPlayerColor[iClient] = iColor;

	if (bHasHumanKey)
		g_smHumanTeammateColors.SetValue(szKey, iColor);

	return true;
}

stock void SetPlayerTeammateColor(int iClient)
{
	if (!IsValidClient(iClient))
		return;

	int iTeam = GetClientTeam(iClient);
	if (iTeam <= CS_TEAM_SPECTATOR)
		return;

	EnsurePlayerTeammateColor(iClient, iTeam);

	if (g_iPlayerResourceEntity != -1 && IsValidEntity(g_iPlayerResourceEntity))
		OnThinkPost(g_iPlayerResourceEntity);
}

public void AutoStop(int iClient, float fVel[3], float fAngles[3])
{
    float fPlayerVelocity[3], fVelAngle[3];
    GetEntPropVector(iClient, Prop_Data, "m_vecAbsVelocity", fPlayerVelocity);

    float fSpeed = GetVectorLength(fPlayerVelocity);
    if (fSpeed < 1.0)
        return;

    GetVectorAngles(fPlayerVelocity, fVelAngle);
    fVelAngle[1] = fAngles[1] - fVelAngle[1];

    float fDirForward[3];
    GetAngleVectors(fVelAngle, fDirForward, NULL_VECTOR, NULL_VECTOR);

    fVel[0] = -fDirForward[0] * fSpeed;
    fVel[1] = -fDirForward[1] * fSpeed;
}

stock int GetNumWinsToClinch()
{
	int iOvertimePlaying = GameRules_GetProp("m_nOvertimePlaying");
	int iMaxRounds = g_cvMaxRounds.IntValue;
	bool bCanClinch = g_cvCanClinch.BoolValue;
	int iOvertimeMaxRounds = g_cvOTMaxRounds.IntValue;

	return (iMaxRounds > 0 && bCanClinch) ? (iMaxRounds / 2) + 1 + iOvertimePlaying * (iOvertimeMaxRounds / 2) : -1;
}

stock bool IsTeamForcing(int iTeam)
{
	return (iTeam == CS_TEAM_T) ? g_bForceT : g_bForceCT;
}

stock bool IsResetRound()
{
	int iMaxRounds = g_cvMaxRounds.IntValue;
	if (g_iCurrentRound == 0 || g_iCurrentRound == iMaxRounds / 2)
		return true;

	int iOTHalf = g_cvOTMaxRounds.IntValue / 2;
	if (iOTHalf > 0 && g_iCurrentRound >= iMaxRounds && (g_iCurrentRound - iMaxRounds) % iOTHalf == 0)
		return true;

	return false;
}

stock bool IsItMyChance(float fChance)
{
    return (fChance > 0.0) && (Math_GetRandomFloat(0.0, 100.0) <= fChance);
}

stock bool IsValidClient(int iClient)
{
	return (iClient > 0 && iClient <= MaxClients && IsClientConnected(iClient) && IsClientInGame(iClient) && !IsClientSourceTV(iClient));
}
