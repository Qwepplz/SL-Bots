#if defined _sl_bots_goal_executor_included
    #endinput
#endif
#define _sl_bots_goal_executor_included
#include <sl_bots_goal_control>
#include <navmesh>

// Fixed executor ABI. These natives are optional until full V4 readiness.
#include <bb_combat>
#include <botmimic_controlled>

#define GOAL_CHANNEL_MOVE 1
#define GOAL_CHANNEL_LOOK 2
#define GOAL_CHANNEL_BUTTONS 4

enum struct GoalOutputCmd {
    float worldMove[2];
    float relativeLook[2];
    int buttons;
    int weaponSelect;
    int buyAction;
    int operationId;
    int weaponEntity;
    int overrideMask;
}

bool g_GoalEnabled;
bool g_GoalPackageReady;
int g_GoalPeerEpoch=-1;
ConVar g_GoalModeCvar;
ConVar g_GoalPackageRootCvar,g_GoalManifestHashCvar,g_GoalSidecarHashCvar;
char g_GoalUtilityServerHash[65];
ConVar g_GoalCaptureCvar;
int g_GoalTelemetryTick[MAXPLAYERS+1][2];
int g_GoalTelemetryEpoch[MAXPLAYERS+1][2];
int g_GoalTelemetryRow[MAXPLAYERS+1][2][128];
int g_GoalExecutedTick[MAXPLAYERS+1],g_GoalOverrideMask[MAXPLAYERS+1];
int g_GoalLifeId[MAXPLAYERS+1];
int g_GoalRequest[MAXPLAYERS+1][2][32];
int g_GoalLastCommandTick[MAXPLAYERS+1];
int g_GoalLastJump[MAXPLAYERS+1];
int g_GoalLastOperation[MAXPLAYERS+1];
int g_GoalOperationResult[MAXPLAYERS+1];
int g_GoalTaskId[MAXPLAYERS+1];
int g_GoalTaskKind[MAXPLAYERS+1];
int g_GoalTaskStatus[MAXPLAYERS+1];
int g_GoalTaskStartTick[MAXPLAYERS+1];
int g_GoalDecisionTick[MAXPLAYERS+1];
int g_GoalMovementTick[MAXPLAYERS+1];
int g_GoalUtilityId[MAXPLAYERS+1];
int g_GoalUtilityStage[MAXPLAYERS+1];
int g_GoalUtilityTask[MAXPLAYERS+1],g_GoalPendingUtilityTask[MAXPLAYERS+1];
int g_GoalMissingTick[MAXPLAYERS+1][16];
int g_GoalMissingCursor[MAXPLAYERS+1];
int g_GoalConsecutive[MAXPLAYERS+1];
int g_GoalLastValidityTick[MAXPLAYERS+1];
StringMap g_GoalSeenJump[MAXPLAYERS+1];
StringMap g_GoalSeenOperation[MAXPLAYERS+1];
bool g_GoalHasDecision[MAXPLAYERS+1], g_GoalHasMovement[MAXPLAYERS+1];
int g_GoalOperationTick[MAXPLAYERS+1], g_GoalOperationMask[MAXPLAYERS+1];
int g_GoalOperationSuccess[MAXPLAYERS+1], g_GoalOperationMoney[MAXPLAYERS+1];
int g_GoalOperationInventory[MAXPLAYERS+1], g_GoalOperationClip[MAXPLAYERS+1];
int g_GoalOperationWeapon[MAXPLAYERS+1];
bool g_GoalBombPlanted;
bool g_GoalRoundOver;
int g_GoalBombTeam;
bool g_GoalBombSeen[MAXPLAYERS+1];
float g_GoalBombPosition[3];

void GoalExecutor_MarkOptional() {
    MarkNativeAsOptional("SLBotsGoal_ReadFrameTime");
    MarkNativeAsOptional("SLBotsGoal_SetPackageHash");
    MarkNativeAsOptional("SLBotsGoal_PeerReady");
    MarkNativeAsOptional("SLBotsGoal_HashFile");
    MarkNativeAsOptional("BBCombat_GetAbiVersion");
    MarkNativeAsOptional("BBCombat_BuildProposal");
    MarkNativeAsOptional("BBCombat_Reset");
    MarkNativeAsOptional("BMControlled_GetAbiVersion");
    MarkNativeAsOptional("BMControlled_Begin");
    MarkNativeAsOptional("BMControlled_PeekFrame");
    MarkNativeAsOptional("BMControlled_Cancel");
    MarkNativeAsOptional("BMControlled_Reset");
    MarkNativeAsOptional("NavMesh_Exists");
    MarkNativeAsOptional("NavMesh_GetArea");
    MarkNativeAsOptional("NavMeshArea_GetID");
}

bool GoalExecutor_Ready() {
    if (!g_GoalPackageReady ||
        GetFeatureStatus(FeatureType_Native,"BBCombat_GetAbiVersion") != FeatureStatus_Available ||
        GetFeatureStatus(FeatureType_Native,"BMControlled_GetAbiVersion") != FeatureStatus_Available ||
        GetFeatureStatus(FeatureType_Native,"NavMesh_GetArea") != FeatureStatus_Available) return false;
    ConVar utilityHash=FindConVar("sm_botmimic_controlled_catalog_sha256");
    char currentHash[65];
    if (utilityHash==null) return false;
    utilityHash.GetString(currentHash,sizeof(currentHash));
    if (!StrEqual(currentHash,g_GoalUtilityServerHash)) return false;
    return SLBotsGoal_GetAbi()==4 && SLBotsGoal_GetCapabilities()==31 &&
        BBCombat_GetAbiVersion()==4 && BMControlled_GetAbiVersion()==4 &&
        GetFeatureStatus(FeatureType_Native,"BBCombat_BuildProposal")==FeatureStatus_Available &&
        GetFeatureStatus(FeatureType_Native,"BBCombat_Reset")==FeatureStatus_Available &&
        GetFeatureStatus(FeatureType_Native,"BMControlled_Begin")==FeatureStatus_Available &&
        GetFeatureStatus(FeatureType_Native,"BMControlled_PeekFrame")==FeatureStatus_Available &&
        GetFeatureStatus(FeatureType_Native,"BMControlled_Cancel")==FeatureStatus_Available &&
        GetFeatureStatus(FeatureType_Native,"BMControlled_Reset")==FeatureStatus_Available && NavMesh_Exists();
}

void GoalExecutor_ResetClient(int client) {
    delete g_GoalSeenJump[client]; delete g_GoalSeenOperation[client];
    g_GoalSeenJump[client]=new StringMap(); g_GoalSeenOperation[client]=new StringMap();
    g_GoalHasDecision[client]=false; g_GoalHasMovement[client]=false;
    g_GoalTelemetryTick[client][0]=-1; g_GoalTelemetryTick[client][1]=-1;
    g_GoalExecutedTick[client]=-1; g_GoalOverrideMask[client]=0;
    g_GoalBombSeen[client]=false; g_GoalOperationMask[client]=0;
    g_GoalOperationSuccess[client]=0;
    g_GoalLifeId[client]++;
    if (g_GoalLifeId[client]<=0) g_GoalLifeId[client]=1;
    g_GoalLastCommandTick[client]=-1; g_GoalLastValidityTick[client]=-1;
    g_GoalLastJump[client]=0; g_GoalLastOperation[client]=0;
    g_GoalOperationResult[client]=0; g_GoalTaskId[client]=0;
    g_GoalTaskKind[client]=SLBOTS_GOAL_TASK_KIND_HOLD;
    g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_CANCELLED;
    g_GoalDecisionTick[client]=0; g_GoalMovementTick[client]=0;
    g_GoalUtilityId[client]=0; g_GoalUtilityStage[client]=0;
    g_GoalConsecutive[client]=0; g_GoalMissingCursor[client]=0;
    for (int i=0; i<16; i++) g_GoalMissingTick[client][i]=-1000000;
    for (int slot=0; slot<2; slot++) for (int i=0; i<32; i++) g_GoalRequest[client][slot][i]=0;
    g_GoalUtilityTask[client]=0; g_GoalPendingUtilityTask[client]=0;
    if (GetFeatureStatus(FeatureType_Native,"BMControlled_Reset")==FeatureStatus_Available) BMControlled_Reset(client);
    if (GetFeatureStatus(FeatureType_Native,"BBCombat_Reset")==FeatureStatus_Available)
        BBCombat_Reset(client,g_Epoch,IsClientInGame(client) ? GetClientUserId(client) : 0);
}

void GoalExecutor_ResetAll() {
    g_GoalBombPlanted=false; g_GoalBombTeam=0; g_GoalRoundOver=false;
    for (int client=1; client<=MaxClients; client++) GoalExecutor_ResetClient(client);
}

void GoalExecutor_Poll(int tick) {
    int packet[SLBOTS_GOAL_ACTION_PACKET_WORDS];
    for (int iteration=0; iteration<64; iteration++) {
        int result=SLBotsGoal_TryReadAction(packet);
        if (result==0) break;
        if (result<0) { if (result != -4) break; continue; }
        if (packet[3]!=g_Epoch || packet[4]<tick-1 || packet[4]>tick) continue;
        int count=packet[5]&65535;
        for (int slot=0; slot<count; slot++) {
            int r[32]; for (int i=0; i<32; i++) r[i]=packet[9+slot*32+i];
            int client=GetClientOfUserId(r[2]);
            if (client<=0 || !IsClientInGame(client) || !IsFakeClient(client) ||
                r[3]!=g_GoalLifeId[client] || r[4]!=g_ControlPolicyGeneration) continue;
            for (int i=0; i<32; i++) g_GoalRequest[client][r[0]&1][i]=r[i];
        }
    }
}

bool GoalExecutor_LegalTarget(int client, float targetPosition[3], int &targetUserId) {
    float ownAngles[3], eye[3]; GetClientEyeAngles(client,ownAngles); GetClientEyePosition(client,eye);
    float best=1000000.0; bool found=false;
    for (int target=1; target<=MaxClients; target++) {
        if (target==client || !IsClientInGame(target) || !IsPlayerAlive(target) ||
            GetClientTeam(target)==GetClientTeam(client) || !CanSeeClient(client,target)) continue;
        float point[3],direction[3],angle[3]; GetClientEyePosition(target,point);
        MakeVectorFromPoints(eye,point,direction); GetVectorAngles(direction,angle);
        float cost=FloatAbs(NormalizeYaw(angle[1]-ownAngles[1]))+FloatAbs(angle[0]-ownAngles[0]);
        if (cost<best) { best=cost; found=true; targetUserId=GetClientUserId(target); for (int i=0;i<3;i++) targetPosition[i]=point[i]; }
    }
    return found;
}

bool GoalExecutor_IsGun(int client) {
    int entity=CurrentWeaponEntity(client); if (entity<=0) return false;
    return entity==GetPlayerWeaponSlot(client,CS_SLOT_PRIMARY) || entity==GetPlayerWeaponSlot(client,CS_SLOT_SECONDARY);
}

bool GoalExecutor_FriendlyInLine(int client, const float angles[3]) {
    float eye[3]; GetClientEyePosition(client,eye);
    Handle trace=TR_TraceRayFilterEx(eye,angles,MASK_SHOT,RayType_Infinite,GoalTraceIgnoreSelf,client);
    int hit=TR_GetEntityIndex(trace); delete trace;
    return hit>0 && hit<=MaxClients && IsClientInGame(hit) &&
        GetClientTeam(hit)==GetClientTeam(client);
}

public bool GoalTraceIgnoreSelf(int entity, int mask, any client) { return entity!=client; }

int GoalExecutor_UtilityFrame(int client,int tick,int task,GoalOutputCmd output) {
    int proposal[BM_CONTROLLED_PROPOSAL_WORDS];
    int stage=BMControlled_PeekFrame(client,g_Epoch,GetClientUserId(client),task,tick,proposal);
    int channels=proposal[5];
    if (channels&GOAL_CHANNEL_MOVE) { output.worldMove[0]=view_as<float>(proposal[0]); output.worldMove[1]=view_as<float>(proposal[1]); }
    if (channels&GOAL_CHANNEL_LOOK) { output.relativeLook[0]=view_as<float>(proposal[2]); output.relativeLook[1]=view_as<float>(proposal[3]); }
    if (channels&GOAL_CHANNEL_BUTTONS) output.buttons=proposal[4];
    if (channels&8) output.weaponEntity=proposal[6];
    output.overrideMask=channels;
    if (channels&GOAL_CHANNEL_MOVE) {
        float length=SquareRoot(output.worldMove[0]*output.worldMove[0]+output.worldMove[1]*output.worldMove[1]);
        if (length>450.0) { output.worldMove[0]*=450.0/length; output.worldMove[1]*=450.0/length; }
    }
    return stage;
}

bool GoalExecutor_ContinueUtility(int client,int tick,GoalOutputCmd output) {
    int task=g_GoalPendingUtilityTask[client]>0 ? g_GoalPendingUtilityTask[client] : g_GoalUtilityTask[client];
    if (task<=0) return false;
    output.worldMove[0]=0.0; output.worldMove[1]=0.0;
    output.relativeLook[0]=0.0; output.relativeLook[1]=0.0;
    output.buttons=0; output.weaponSelect=-1; output.buyAction=-1; output.operationId=0;
    output.weaponEntity=-1; output.overrideMask=0;
    BMControlled_Cancel(client,g_Epoch,GetClientUserId(client),task,2);
    int stage=GoalExecutor_UtilityFrame(client,tick,task,output);
    g_GoalUtilityTask[client]=0; g_GoalPendingUtilityTask[client]=stage<6 ? task : 0;
    if (task==g_GoalTaskId[client]) {
        g_GoalUtilityStage[client]=stage;
        g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_FAILED;
    }
    return output.overrideMask!=0;
}

bool GoalExecutor_Resolve(int client, int commandTick, const int request[32], GoalOutputCmd outputCmd) {
    if (!SLBotsGoal_IsRequestValid(request) || request[0]!=commandTick || request[1]!=commandTick-1 ||
        request[2]!=GetClientUserId(client) || request[3]!=g_GoalLifeId[client] ||
        request[4]!=g_ControlPolicyGeneration || request[27]==0) return false;
    if ((request[27]&SLBOTS_GOAL_REQUEST_VALID_TASK) && request[1]-request[6]>128) return false;
    if ((request[27]&SLBOTS_GOAL_REQUEST_VALID_MOVEMENT) && request[1]-request[7]>=48) return false;
    if (g_GoalLastCommandTick[client]==commandTick) return false;
    g_GoalLastCommandTick[client]=commandTick;
    outputCmd.worldMove[0]=0.0; outputCmd.worldMove[1]=0.0;
    outputCmd.relativeLook[0]=0.0; outputCmd.relativeLook[1]=0.0;
    outputCmd.buttons=0; outputCmd.weaponSelect=-1; outputCmd.buyAction=-1; outputCmd.operationId=0;
    outputCmd.weaponEntity=-1; outputCmd.overrideMask=0;
    float angles[3]; GetClientEyeAngles(client,angles);
    if (request[27]&SLBOTS_GOAL_REQUEST_VALID_MOVEMENT) {
        outputCmd.worldMove[0]=view_as<float>(request[12]); outputCmd.worldMove[1]=view_as<float>(request[13]);
    }
    if (request[27]&SLBOTS_GOAL_REQUEST_VALID_LOOK) {
        outputCmd.relativeLook[0]=ClampFloat(NormalizeYaw(view_as<float>(request[17])-angles[1]),-3.0,3.0);
        outputCmd.relativeLook[1]=ClampFloat(view_as<float>(request[18])-angles[0],-2.0,2.0);
    }
    if (g_GoalUtilityTask[client]>0 && (g_GoalTaskId[client]!=request[5] ||
        request[8]!=SLBOTS_GOAL_TASK_KIND_UTILITY)) {
        BMControlled_Cancel(client,g_Epoch,GetClientUserId(client),g_GoalUtilityTask[client],1);
        if (g_GoalUtilityStage[client]>=3 && g_GoalUtilityStage[client]<6)
            g_GoalPendingUtilityTask[client]=g_GoalUtilityTask[client];
        g_GoalUtilityTask[client]=0;
    }
    if (g_GoalTaskId[client]!=request[5]) {
        g_GoalUtilityStage[client]=0;
        g_GoalTaskId[client]=request[5]; g_GoalTaskStartTick[client]=commandTick;
        g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_RUNNING;
    }
    g_GoalTaskKind[client]=request[8];
    if (request[27]&SLBOTS_GOAL_REQUEST_VALID_TASK) { g_GoalDecisionTick[client]=request[6]; g_GoalHasDecision[client]=true; }
    if (request[27]&SLBOTS_GOAL_REQUEST_VALID_MOVEMENT) { g_GoalMovementTick[client]=request[7]; g_GoalHasMovement[client]=true; }
    g_GoalUtilityId[client]=request[11];
    bool lockedButtons=false, utilityMove=false;
    bool pendingUtility=g_GoalPendingUtilityTask[client]>0;
    bool exclusive=pendingUtility || request[8]==SLBOTS_GOAL_TASK_KIND_PLANT || request[8]==SLBOTS_GOAL_TASK_KIND_DEFUSE ||
        request[8]==SLBOTS_GOAL_TASK_KIND_UTILITY;
    if (!exclusive && (request[21]&SLBOTS_GOAL_REQUEST_FLAGS_VISIBLE_ENEMY) && GoalExecutor_IsGun(client)) {
        float target[3]; int targetUserId,targets[BB_COMBAT_TARGET_WORDS],proposal[BB_COMBAT_PROPOSAL_WORDS];
        int count=GoalExecutor_LegalTarget(client,target,targetUserId) ? 1 : 0;
        targets[0]=targetUserId; targets[1]=BB_COMBAT_REQUIRED_TARGET_FLAGS;
        for (int i=0;i<3;i++) targets[2+i]=view_as<int>(target[i]);
        targets[6]=commandTick;
        if (BBCombat_BuildProposal(client,g_Epoch,GetClientUserId(client),request[5],targets,count,1,proposal)) {
            if (proposal[3]&GOAL_CHANNEL_LOOK) {
                outputCmd.relativeLook[0]=view_as<float>(proposal[0]); outputCmd.relativeLook[1]=view_as<float>(proposal[1]);
            }
            if (proposal[3]&GOAL_CHANNEL_BUTTONS) outputCmd.buttons|=proposal[2]&(IN_ATTACK|IN_ATTACK2);
        }
    }
    if (pendingUtility || request[8]==SLBOTS_GOAL_TASK_KIND_UTILITY) {
        int task=pendingUtility ? g_GoalPendingUtilityTask[client] : request[5];
        int stage=7;
        if (pendingUtility || BMControlled_Begin(client,g_Epoch,GetClientUserId(client),task,request[11])!=7) {
            if (!pendingUtility) g_GoalUtilityTask[client]=task;
            stage=GoalExecutor_UtilityFrame(client,commandTick,task,outputCmd);
            utilityMove=(outputCmd.overrideMask&GOAL_CHANNEL_MOVE)!=0;
            lockedButtons=(outputCmd.overrideMask&GOAL_CHANNEL_BUTTONS)!=0;
        }
        if (pendingUtility) {
            if (stage>=6) g_GoalPendingUtilityTask[client]=0;
        } else {
            g_GoalUtilityStage[client]=stage;
            if (stage==7) { g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_FAILED; outputCmd.buttons=0; }
        }
    }
    int active=CurrentWeaponEntity(client); char classname[64];
    if (active>0) GetEntityClassname(active,classname,sizeof(classname));
    if (!pendingUtility && request[8]==SLBOTS_GOAL_TASK_KIND_PLANT && GetClientTeam(client)==CS_TEAM_T &&
        GoalBridge_WeaponEntity(client,14)>0 && HasEntProp(client,Prop_Send,"m_bInBombZone") &&
        GetEntProp(client,Prop_Send,"m_bInBombZone")) {
        outputCmd.worldMove[0]=0.0; outputCmd.worldMove[1]=0.0;
        outputCmd.relativeLook[0]=0.0; outputCmd.relativeLook[1]=0.0; lockedButtons=true;
        bool holdingC4=StrEqual(classname,"weapon_c4");
        outputCmd.buttons=holdingC4 ? IN_ATTACK : 0;
        outputCmd.overrideMask|=GOAL_CHANNEL_MOVE|GOAL_CHANNEL_LOOK|GOAL_CHANNEL_BUTTONS;
        if (!holdingC4) { outputCmd.weaponSelect=14; outputCmd.overrideMask|=8; }
    }
    if (!pendingUtility && request[8]==SLBOTS_GOAL_TASK_KIND_DEFUSE && GoalBridge_CanDefuse(client)) {
        outputCmd.worldMove[0]=0.0; outputCmd.worldMove[1]=0.0; outputCmd.buttons=IN_USE; lockedButtons=true;
        outputCmd.relativeLook[0]=0.0; outputCmd.relativeLook[1]=0.0;
        outputCmd.overrideMask|=GOAL_CHANNEL_MOVE|GOAL_CHANNEL_LOOK|GOAL_CHANNEL_BUTTONS;
    }
    int stance=utilityMove ? ((outputCmd.buttons&IN_DUCK) ? 2 : ((outputCmd.buttons&IN_SPEED) ? 1 : 0)) : request[14];
    if (!utilityMove && (request[21]&SLBOTS_GOAL_REQUEST_FLAGS_SILENT) && stance==0) stance=1;
    if (stance==1) outputCmd.buttons|=IN_SPEED;
    if (stance==2) outputCmd.buttons|=IN_DUCK;
    float length=SquareRoot(outputCmd.worldMove[0]*outputCmd.worldMove[0]+outputCmd.worldMove[1]*outputCmd.worldMove[1]);
    float limit=utilityMove ? 450.0 : (stance==2 ? 100.0 : (stance==1 ? 225.0 : 450.0));
    if (length>limit) {
        outputCmd.worldMove[0]*=limit/length; outputCmd.worldMove[1]*=limit/length;
        outputCmd.overrideMask|=GOAL_CHANNEL_MOVE;
    }
    if ((request[27]&SLBOTS_GOAL_REQUEST_VALID_JUMP) && request[15]!=0 && GoalConsumeId(g_GoalSeenJump[client],request[15])) {
        if (!lockedButtons) outputCmd.buttons|=IN_JUMP; g_GoalLastJump[client]=request[15];
    }
    if (!lockedButtons && !pendingUtility && (request[27]&SLBOTS_GOAL_REQUEST_VALID_OPERATION) && request[25]!=0 &&
        GoalConsumeId(g_GoalSeenOperation[client],request[25])) {
        g_GoalLastOperation[client]=request[25]; outputCmd.operationId=request[25];
        if (request[27]&SLBOTS_GOAL_REQUEST_VALID_WEAPON) outputCmd.weaponSelect=request[19];
        if (request[27]&SLBOTS_GOAL_REQUEST_VALID_BUY) outputCmd.buyAction=request[20];
        if ((request[21]&SLBOTS_GOAL_REQUEST_FLAGS_RELOAD) && GoalExecutor_IsGun(client)) outputCmd.buttons|=IN_RELOAD;
    }
    return true;
}

bool GoalBridge_CanDefuse(int client) {
    if (GetClientTeam(client)!=CS_TEAM_CT) return false;
    int bomb=FindEntityByClassname(-1,"planted_c4"); if (bomb<0) return false;
    float own[3],target[3]; GetClientAbsOrigin(client,own); GetEntPropVector(bomb,Prop_Send,"m_vecOrigin",target);
    return GetVectorDistance(own,target)<=80.0 && GoalBridge_BombKnown(client,bomb,target);
}

void GoalBridge_RecordValidity(int client, int slot, int tick, bool valid) {
    if (g_GoalLastValidityTick[client]==tick) return;
    if (tick-g_GoalLastValidityTick[client]>1) g_GoalConsecutive[client]=0;
    g_GoalLastValidityTick[client]=tick;
    if (valid) { g_GoalConsecutive[client]=0; return; }
    if (g_GoalPerfCvar!=null && g_GoalPerfCvar.BoolValue) g_GoalPerfMiss++;
    g_GoalConsecutive[client]++;
    g_GoalMissingTick[client][g_GoalMissingCursor[client]++%16]=tick;
    int count=0; for (int i=0;i<16;i++) if (g_GoalMissingTick[client][i]>tick-128) count++;
    if (g_GoalConsecutive[client]>=8 || count>=16) {
        BMControlled_Reset(client); g_GoalPendingUtilityTask[client]=0; SetPermanentFallback(slot);
    }
}

Action GoalBridge_RunCmd(int client, int slot, int &buttons, int &impulse,
    float vel[3], float angles[3], int &weapon, int &subtype, int mouse[2]) {
    if (!IsPlayerAlive(client) || g_GoalRoundOver) return Plugin_Continue;
    int tick=GetGameTickCount();
    if (g_GoalLastCommandTick[client]==tick) return Plugin_Continue;
    if (!GoalExecutor_Ready()) { SetPermanentFallback(slot); SLBotsGoal_Close(); g_Open=false; return Plugin_Continue; }
    if (!SLBotsGoal_PeerReady()) {
        if (g_GoalPeerEpoch==g_Epoch) SetPermanentFallback(slot);
        return Plugin_Continue;
    }
    g_GoalPeerEpoch=g_Epoch;
    GoalExecutor_Poll(tick);
    int request[32]; for (int i=0;i<32;i++) request[i]=g_GoalRequest[client][tick&1][i];
    GoalOutputCmd output; bool valid=true;
    if (!GoalExecutor_Resolve(client,tick,request,output)) {
        valid=false;
        GoalBridge_RecordValidity(client,slot,tick,false);
        if (g_BotPermanentFallback[slot]) return Plugin_Continue;
        g_GoalLastCommandTick[client]=tick;
        if (!GoalExecutor_ContinueUtility(client,tick,output)) {
            ApplyNeutralAction(client,buttons,impulse,vel,angles,weapon,subtype,mouse);
            return Plugin_Changed;
        }
    } else {
        GoalBridge_RecordValidity(client,slot,tick,true);
        if (g_GoalPerfCvar!=null && g_GoalPerfCvar.BoolValue) {
            g_GoalPerfValid++;
            if (tick-request[7]>g_GoalPerfMaxMoveAge) g_GoalPerfMaxMoveAge=tick-request[7];
            if (tick-request[6]>g_GoalPerfMaxDecisionAge) g_GoalPerfMaxDecisionAge=tick-request[6];
        }
        GoalBridge_TaskFeedback(client,request,output);
    }
    GetClientEyeAngles(client,angles);
    angles[1]=NormalizeYaw(angles[1]+output.relativeLook[0]);
    angles[0]=NormalizePitch(angles[0]+output.relativeLook[1]); angles[2]=0.0;
    float yaw=DegToRad(angles[1]);
    vel[0]=output.worldMove[0]*Cosine(yaw)+output.worldMove[1]*Sine(yaw);
    vel[1]=output.worldMove[0]*Sine(yaw)-output.worldMove[1]*Cosine(yaw); vel[2]=0.0;
    buttons=output.buttons; impulse=0; subtype=0; mouse[0]=0; mouse[1]=0;
    if ((buttons&(IN_ATTACK|IN_ATTACK2)) && GoalExecutor_IsGun(client) && GoalExecutor_FriendlyInLine(client,angles)) {
        buttons&=~(IN_ATTACK|IN_ATTACK2); output.overrideMask|=GOAL_CHANNEL_BUTTONS;
    }
    if (valid) g_GoalExecutedTick[client]=tick; // Safe completion has no new model request.
    g_GoalOverrideMask[client]=output.overrideMask;
    int selected=GoalBridge_OwnsEntity(client,output.weaponEntity) ? output.weaponEntity :
        (output.weaponSelect>=0 ? GoalBridge_WeaponEntity(client,output.weaponSelect) : -1);
    GoalBridge_BeginOperation(client,tick,output,selected);
    if (selected>0) weapon=selected; else weapon=CurrentWeaponEntity(client);
    if (output.buyAction>0 && output.buyAction<=9 && HasEntProp(client,Prop_Send,"m_bInBuyZone") &&
        GetEntProp(client,Prop_Send,"m_bInBuyZone")) {
        // Reset the V1 action-value guard: V4 de-duplicates by operation_id.
        g_LastBuyAction[slot]=0; ExecuteBuyAction(client,slot,output.buyAction);
    }
    return Plugin_Changed;
}

void GoalBridge_BuildObservation(int output[SLBOTS_GOAL_OBSERVATION_PACKET_WORDS], int tick, int phase) {
    int old[SLBOTS_OBSERVATION_PACKET_WORDS];
    bool measure=g_GoalPerfCvar!=null && g_GoalPerfCvar.BoolValue && g_GoalEnabled;
    if (measure) g_GoalLegacyProfiler.Start();
    BuildObservationPacket(old,tick,phase);
    if (measure) { g_GoalLegacyProfiler.Stop(); g_GoalPerfLegacySum+=g_GoalLegacyProfiler.Time*1000.0; }
    for (int i=0;i<SLBOTS_GOAL_OBSERVATION_PACKET_WORDS;i++) output[i]=0;
    for (int i=0;i<9;i++) output[i]=old[i];
    output[1]=0x00325354; output[2]=(SLBOTS_GOAL_OBSERVATION_PACKET_BYTES<<16)|2;
    for (int slot=0;slot<g_BotCount;slot++) {
        int client=g_BotClients[slot]; int base=9+slot*128;
        if (g_GoalLifeId[client]<=0) g_GoalLifeId[client]=1;
        for (int i=0;i<64;i++) output[base+i]=old[9+slot*64+i];
        int r[32]; for (int i=0;i<32;i++) r[i]=g_GoalRequest[client][tick&1][i];
        output[base+64]=GetClientUserId(client); output[base+65]=g_GoalLifeId[client];
        int mask=SLBOTS_GOAL_CONTEXT_VALID_MONEY|SLBOTS_GOAL_CONTEXT_VALID_INVENTORY|
            SLBOTS_GOAL_CONTEXT_VALID_EYE|SLBOTS_GOAL_CONTEXT_VALID_TASK|
            SLBOTS_GOAL_CONTEXT_VALID_OPERATION|SLBOTS_GOAL_CONTEXT_VALID_VELOCITY;
        if (GetFeatureStatus(FeatureType_Native,"NavMesh_GetArea")==FeatureStatus_Available && NavMesh_Exists()) {
            float position[3]; GetClientAbsOrigin(client,position);
            CNavArea area=NavMesh_GetArea(position);
            if (view_as<int>(area)>=0) { mask|=SLBOTS_GOAL_CONTEXT_VALID_NAV; output[base+67]=area.ID; }
        }
        output[base+68]=GetEntProp(client,Prop_Send,"m_iAccount");
        output[base+69]=GoalBridge_Inventory(client);
        float own[3],eye[3],velocity[3]; GetClientAbsOrigin(client,own); GetClientEyePosition(client,eye);
        GetEntPropVector(client,Prop_Data,"m_vecVelocity",velocity);
        for (int i=0;i<3;i++) { output[base+74+i]=view_as<int>(eye[i]-own[i]); output[base+88+i]=view_as<int>(velocity[i]); }
        output[base+77]=g_GoalTaskId[client]; output[base+78]=g_GoalTaskStatus[client];
        if (g_GoalHasDecision[client] && g_GoalHasMovement[client]) {
            mask|=SLBOTS_GOAL_CONTEXT_VALID_MODEL_TICKS;
            output[base+84]=g_GoalDecisionTick[client]; output[base+85]=g_GoalMovementTick[client];
        }
        mask|=SLBOTS_GOAL_CONTEXT_VALID_BOMB;
        int bomb=FindEntityByClassname(-1,"planted_c4"); float bombPosition[3];
        if (g_GoalBombPlanted) output[base+70]|=1;
        if (bomb>0) {
            GetEntPropVector(bomb,Prop_Send,"m_vecOrigin",bombPosition);
            if (GoalBridge_BombKnown(client,bomb,bombPosition)) {
                output[base+70]|=2;
                for (int i=0;i<3;i++) output[base+71+i]=view_as<int>(bombPosition[i]);
            }
        }
        if (GoalBridge_WeaponEntity(client,14)>0) output[base+70]|=4;
        if (GoalBridge_CanDefuse(client)) output[base+70]|=8;
        GoalBridge_CheckOperation(client,tick);
        output[base+86]=g_GoalLastOperation[client]; output[base+87]=g_GoalOperationResult[client];
        if (g_GoalTaskKind[client]==SLBOTS_GOAL_TASK_KIND_UTILITY) {
            mask|=SLBOTS_GOAL_CONTEXT_VALID_UTILITY; output[base+82]=g_GoalUtilityId[client]; output[base+83]=g_GoalUtilityStage[client];
        }
        output[base+66]=mask;
        g_GoalTelemetryTick[client][tick&1]=tick; g_GoalTelemetryEpoch[client][tick&1]=g_Epoch;
        for (int i=0;i<128;i++) g_GoalTelemetryRow[client][tick&1][i]=output[base+i];
    }
    output[8]=SLBotsGoal_Crc32(output,SLBOTS_GOAL_OBSERVATION_PACKET_BYTES);
}

void GoalBridge_SetMode() {
    bool wanted=g_GoalModeCvar!=null && g_GoalModeCvar.BoolValue;
    if (wanted && !GoalExecutor_Ready()) { LogError("V4 handshake rejected: complete bundle/executor/nav readiness required"); return; }
    if (g_GoalEnabled==wanted) return;
    if (g_Open) { if (g_GoalEnabled) SLBotsGoal_Close(); else SLBots_Close(); g_Open=false; }
    g_GoalEnabled=wanted; GoalExecutor_ResetAll();
    g_Open=wanted ? SLBotsGoal_Open(g_IpcName,g_Epoch,64,2,4,31)>0 : SLBots_Open(g_IpcName,g_Epoch,64)>0;
}

public void GoalModeChanged(ConVar convar, const char[] before, const char[] after) { GoalBridge_SetMode(); }

public void GoalPlayerSpawn(Event event, const char[] name, bool dontBroadcast) {
    int client=GetClientOfUserId(event.GetInt("userid")); if (client>0) GoalExecutor_ResetClient(client);
}

public void GoalBombFeedback(Event event, const char[] name, bool dontBroadcast) {
    int client=GetClientOfUserId(event.GetInt("userid"));
    if (StrEqual(name,"bomb_planted")) {
        g_GoalBombPlanted=true;
        if (client>0) { g_GoalBombTeam=GetClientTeam(client); GetClientAbsOrigin(client,g_GoalBombPosition); }
    } else g_GoalBombPlanted=false;
    if (client<=0) return;
    int kind=StrEqual(name,"bomb_planted") ? SLBOTS_GOAL_TASK_KIND_PLANT : SLBOTS_GOAL_TASK_KIND_DEFUSE;
    if (g_GoalTaskId[client]>0 && g_GoalTaskKind[client]==kind && GetGameTickCount()>=g_GoalTaskStartTick[client])
        g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_COMPLETED;
}


bool GoalConsumeId(StringMap ledger, int id) {
    char key[16]; IntToString(id,key,sizeof(key)); int ignored;
    if (ledger.GetValue(key,ignored)) return false;
    ledger.SetValue(key,1); return true;
}

int GoalBridge_WeaponEntity(int client, int modelId) {
    if (modelId<0 || modelId>=16 || !HasEntProp(client,Prop_Send,"m_hMyWeapons")) return -1;
    int count=GetEntPropArraySize(client,Prop_Send,"m_hMyWeapons");
    for (int i=0;i<count;i++) {
        int entity=GetEntPropEnt(client,Prop_Send,"m_hMyWeapons",i);
        if (entity>MaxClients && IsValidEntity(entity) && WeaponModelId(entity)==modelId) return entity;
    }
    return -1;
}

int GoalBridge_Inventory(int client) {
    int mask=0;
    if (HasEntProp(client,Prop_Send,"m_hMyWeapons")) {
        int count=GetEntPropArraySize(client,Prop_Send,"m_hMyWeapons");
        for (int i=0;i<count;i++) {
            int entity=GetEntPropEnt(client,Prop_Send,"m_hMyWeapons",i);
            if (entity>MaxClients && IsValidEntity(entity)) mask|=1<<WeaponModelId(entity);
        }
    }
    if (GetEntProp(client,Prop_Send,"m_ArmorValue")>0) mask|=1<<16;
    if (HasEntProp(client,Prop_Send,"m_bHasHelmet") && GetEntProp(client,Prop_Send,"m_bHasHelmet")) mask|=1<<17;
    if (HasEntProp(client,Prop_Send,"m_bHasDefuser") && GetEntProp(client,Prop_Send,"m_bHasDefuser")) mask|=1<<18;
    return mask;
}

bool GoalBridge_BombKnown(int client, int bomb, const float position[3]) {
    if (g_GoalBombTeam==GetClientTeam(client) || g_GoalBombSeen[client]) return true;
    if (IsClientFlashed(client)) return false;
    float eye[3],angles[3],viewForward[3],right[3],up[3],direction[3],point[3];
    GetClientEyePosition(client,eye); GetClientEyeAngles(client,angles);
    for (int i=0;i<3;i++) point[i]=position[i]; point[2]+=5.0;
    if (SmokeLineOccluded(eye,point)) return false;
    GetAngleVectors(angles,viewForward,right,up); MakeVectorFromPoints(eye,point,direction);
    if (NormalizeVector(direction,direction)>0.0 && GetVectorDotProduct(viewForward,direction)<0.15) return false;
    Handle trace=TR_TraceRayFilterEx(eye,point,MASK_VISIBLE,RayType_EndPoint,TraceFilterIgnorePlayers);
    bool visible=!TR_DidHit(trace) || TR_GetEntityIndex(trace)==bomb; delete trace;
    if (visible) g_GoalBombSeen[client]=true;
    return visible;
}

void GoalBridge_BeginOperation(int client, int tick, GoalOutputCmd output, int selected) {
    if (output.operationId==0) return;
    int mask=0;
    if (output.weaponSelect>=0 && selected>0) mask|=1;
    if (output.buyAction>0 && output.buyAction<=9 && HasEntProp(client,Prop_Send,"m_bInBuyZone") &&
        GetEntProp(client,Prop_Send,"m_bInBuyZone")) mask|=2;
    if (output.buttons&IN_RELOAD) mask|=4;
    g_GoalOperationMask[client]=mask; g_GoalOperationSuccess[client]=0;
    g_GoalOperationTick[client]=tick; g_GoalOperationResult[client]=mask ? 2 : 3;
    g_GoalOperationMoney[client]=GetEntProp(client,Prop_Send,"m_iAccount");
    g_GoalOperationInventory[client]=GoalBridge_Inventory(client);
    g_GoalOperationWeapon[client]=selected>0 ? EntIndexToEntRef(selected) : INVALID_ENT_REFERENCE;
    int active=CurrentWeaponEntity(client);
    g_GoalOperationClip[client]=active>0 && HasEntProp(active,Prop_Send,"m_iClip1") ? GetEntProp(active,Prop_Send,"m_iClip1") : -1;
}

void GoalBridge_CheckOperation(int client, int tick) {
    if (g_GoalOperationResult[client]!=2) return;
    int mask=g_GoalOperationMask[client],active=CurrentWeaponEntity(client);
    if ((mask&1) && active>0 && EntIndexToEntRef(active)==g_GoalOperationWeapon[client]) g_GoalOperationSuccess[client]|=1;
    if ((mask&2) && (GetEntProp(client,Prop_Send,"m_iAccount")<g_GoalOperationMoney[client] ||
        GoalBridge_Inventory(client)!=g_GoalOperationInventory[client])) g_GoalOperationSuccess[client]|=2;
    if ((mask&4) && active>0 && HasEntProp(active,Prop_Send,"m_iClip1") &&
        GetEntProp(active,Prop_Send,"m_iClip1")>g_GoalOperationClip[client]) g_GoalOperationSuccess[client]|=4;
    if ((g_GoalOperationSuccess[client]&mask)==mask) g_GoalOperationResult[client]=1;
    else if (tick-g_GoalOperationTick[client]>=512) g_GoalOperationResult[client]=3;
}


void GoalBridge_TaskFeedback(int client, const int request[32], GoalOutputCmd output) {
    int kind=g_GoalTaskKind[client];
    if (g_GoalPendingUtilityTask[client]>0) return;
    if (kind==SLBOTS_GOAL_TASK_KIND_UTILITY) {
        if (g_GoalUtilityStage[client]==SLBOTS_GOAL_UTILITY_STAGE_COMPLETED) g_GoalTaskStatus[client]=SLBOTS_GOAL_TASK_STATUS_COMPLETED;
        if (g_GoalTaskStatus[client]==SLBOTS_GOAL_TASK_STATUS_FAILED ||
            g_GoalTaskStatus[client]==SLBOTS_GOAL_TASK_STATUS_COMPLETED) {
            output.worldMove[0]=0.0; output.worldMove[1]=0.0; output.buttons=0;
        }
        return;
    }
    if (!(request[27]&SLBOTS_GOAL_REQUEST_VALID_GOAL)) return;
    float own[3],goal[3]; GetClientAbsOrigin(client,own);
    for (int i=0;i<3;i++) goal[i]=view_as<float>(request[22+i]);
    bool areaCorrect=false;
    if (kind==SLBOTS_GOAL_TASK_KIND_FOLLOW) {
        int teammate=GetClientOfUserId(request[10]);
        if (teammate>0 && IsClientInGame(teammate) && IsPlayerAlive(teammate) &&
            GetClientTeam(teammate)==GetClientTeam(client)) {
            GetClientAbsOrigin(teammate,goal); areaCorrect=true;
        }
    } else if (NavMesh_Exists()) {
        CNavArea current=NavMesh_GetArea(own);
        areaCorrect=view_as<int>(current)>=0 && current.ID==request[10];
    }
    float radius=kind==SLBOTS_GOAL_TASK_KIND_FOLLOW ? 96.0 : 32.0;
    float dx=own[0]-goal[0],dy=own[1]-goal[1];
    bool arrived=areaCorrect && SquareRoot(dx*dx+dy*dy)<=radius && FloatAbs(own[2]-goal[2])<=18.0;
    if (kind==SLBOTS_GOAL_TASK_KIND_MOVE || kind==SLBOTS_GOAL_TASK_KIND_HOLD || kind==SLBOTS_GOAL_TASK_KIND_FOLLOW) {
        g_GoalTaskStatus[client]=arrived ? SLBOTS_GOAL_TASK_STATUS_ARRIVED : SLBOTS_GOAL_TASK_STATUS_RUNNING;
        if (arrived) {
            if (output.worldMove[0]!=0.0 || output.worldMove[1]!=0.0) output.overrideMask|=GOAL_CHANNEL_MOVE;
            output.worldMove[0]=0.0; output.worldMove[1]=0.0;
        }
    }
}


bool GoalBridge_OwnsEntity(int client,int entity) {
    if (entity<=MaxClients || !IsValidEntity(entity) || !HasEntProp(entity,Prop_Send,"m_hOwnerEntity") ||
        GetEntPropEnt(entity,Prop_Send,"m_hOwnerEntity")!=client) return false;
    int count=GetEntPropArraySize(client,Prop_Send,"m_hMyWeapons");
    for (int i=0;i<count;i++) if (GetEntPropEnt(client,Prop_Send,"m_hMyWeapons",i)==entity) return true;
    return false;
}


bool GoalPackage_HashMatches(const char[] path,const char[] expected) {
    char actual[65];
    return strlen(expected)==64 && SLBotsGoal_HashFile(path,actual,sizeof(actual)) && StrEqual(actual,expected);
}

void GoalPackage_Invalidate() {
    g_GoalPackageReady=false; g_GoalUtilityServerHash[0]=0;
    if (g_Open) { if (g_GoalEnabled) SLBotsGoal_Close(); else SLBots_Close(); g_Open=false; }
    g_Epoch++; ResetRuntimeState();
}

public void GoalPackageChanged(ConVar cvar,const char[] before,const char[] after) {
    GoalPackage_Invalidate();
}

void GoalPackage_Configure() {
    g_GoalPackageRootCvar=CreateConVar("sl_bots_goal_package_root","","Complete immutable V4 generation path",FCVAR_PROTECTED);
    g_GoalManifestHashCvar=CreateConVar("sl_bots_goal_manifest_sha256","","Full V4 manifest SHA256",FCVAR_PROTECTED);
    g_GoalSidecarHashCvar=CreateConVar("sl_bots_goal_sidecar_sha256","","Full server sidecar SHA256",FCVAR_PROTECTED);
    g_GoalPackageRootCvar.AddChangeHook(GoalPackageChanged);
    g_GoalManifestHashCvar.AddChangeHook(GoalPackageChanged);
    g_GoalSidecarHashCvar.AddChangeHook(GoalPackageChanged);
    RegServerCmd("sl_bots_goal_load",GoalPackage_LoadCommand);
}

bool GoalPackage_CheckDependency(KeyValues kv,const char[] role,const char[] root) {
    char filename[PLATFORM_MAX_PATH],hash[65],path[PLATFORM_MAX_PATH];
    kv.GetString("path",filename,sizeof(filename)); kv.GetString("sha256",hash,sizeof(hash));
    if (!filename[0] || StrContains(filename,"..")>=0 || StrContains(filename,":")>=0 ||
        StrContains(filename,"/")>=0 || StrContains(filename,"\\")>=0) return false;
    Format(path,sizeof(path),"%s/%s",root,filename);
    if (!GoalPackage_HashMatches(path,hash)) return false;
    char installed[PLATFORM_MAX_PATH]; installed[0]=0;
    if (StrEqual(role,"native")) BuildPath(Path_SM,installed,sizeof(installed),"extensions/sl_bots_ipc.ext.dll");
    else if (StrEqual(role,"bridge")) BuildPath(Path_SM,installed,sizeof(installed),"plugins/sl_bots_bridge.smx");
    else if (StrEqual(role,"combat")) BuildPath(Path_SM,installed,sizeof(installed),"plugins/bot_combat.smx");
    else if (StrEqual(role,"mimic")) BuildPath(Path_SM,installed,sizeof(installed),"plugins/botmimic.smx");
    else if (StrEqual(role,"nav_provider")) BuildPath(Path_SM,installed,sizeof(installed),"plugins/navmesh.smx");
    else if (StrEqual(role,"utility_server")) {
        BuildPath(Path_SM,installed,sizeof(installed),"data/sl_bots_goal_utility.kv");
        strcopy(g_GoalUtilityServerHash,sizeof(g_GoalUtilityServerHash),hash);
    }
    return !installed[0] || GoalPackage_HashMatches(installed,hash);
}

bool GoalPackage_Load() {
    GoalPackage_Invalidate();
    if (GetFeatureStatus(FeatureType_Native,"SLBotsGoal_HashFile")!=FeatureStatus_Available ||
        GetFeatureStatus(FeatureType_Native,"SLBotsGoal_SetPackageHash")!=FeatureStatus_Available) return false;
    char root[PLATFORM_MAX_PATH],manifestHash[65],sidecarHash[65],path[PLATFORM_MAX_PATH],value[65];
    g_GoalPackageRootCvar.GetString(root,sizeof(root));
    g_GoalManifestHashCvar.GetString(manifestHash,sizeof(manifestHash));
    g_GoalSidecarHashCvar.GetString(sidecarHash,sizeof(sidecarHash));
    if (!root[0] || strlen(manifestHash)!=64 || strlen(sidecarHash)!=64) return false;
    Format(path,sizeof(path),"%s/manifest.json",root);
    if (!GoalPackage_HashMatches(path,manifestHash)) return false;
    Format(path,sizeof(path),"%s/server-package.kv",root);
    if (!GoalPackage_HashMatches(path,sidecarHash)) return false;
    KeyValues kv=new KeyValues("GoalControlPackageV4");
    bool valid=kv.ImportFromFile(path);
    kv.GetString("manifest_sha256",value,sizeof(value)); valid=valid && StrEqual(value,manifestHash);
    kv.GetString("purpose",value,sizeof(value)); valid=valid && StrEqual(value,"test_only");
    kv.GetString("precision",value,sizeof(value)); valid=valid && StrEqual(value,"fp32");
    char map[64]; GetCurrentMap(map,sizeof(map));
    valid=valid && StrEqual(map,"de_mirage") && kv.GetNum("schema")==4 && kv.GetNum("ipc_abi")==4 &&
        kv.GetNum("protocol_schema")==2 && kv.GetNum("combat_abi")==4 && kv.GetNum("utility_abi")==4 &&
        kv.GetNum("model_abi")==4 && kv.GetNum("server_hz")==128 && kv.GetNum("hard_min_ticks")==2 &&
        kv.GetNum("live_nav_provider")==1 && FloatAbs(GetTickInterval()-1.0/128.0)<0.000001;
    int decisionHz=kv.GetNum("decision_hz"),movementHz=kv.GetNum("movement_hz"),generation=kv.GetNum("generation",-1);
    valid=valid && decisionHz>=2 && decisionHz<=64 && movementHz>=2 && movementHz<=64 && generation>=0;
    if (valid) valid=128%decisionHz==0 && 128%movementHz==0;
    kv.GetString("completion_sha256",value,sizeof(value));
    Format(path,sizeof(path),"%s/complete.json",root); valid=valid && GoalPackage_HashMatches(path,value);
    kv.GetString("bsp_sha256",value,sizeof(value)); BuildPath(Path_SM,path,sizeof(path),"../../maps/de_mirage.bsp");
    valid=valid && GoalPackage_HashMatches(path,value);
    kv.GetString("nav_sha256",value,sizeof(value)); BuildPath(Path_SM,path,sizeof(path),"../../maps/de_mirage.nav");
    valid=valid && GoalPackage_HashMatches(path,value);
    static const char roles[16][24]={"decision","movement","nav_graph","anchors","utility","training_config","dataset",
        "decision_training","movement_training","native","bridge","combat","mimic","nav_provider","numerics","utility_server"};
    for (int i=0;i<16 && valid;i++) {
        kv.Rewind();
        valid=kv.JumpToKey("files") && kv.JumpToKey(roles[i]) && GoalPackage_CheckDependency(kv,roles[i],root);
    }
    kv.Rewind();
    if (valid && kv.JumpToKey("files") && kv.GotoFirstSubKey()) {
        do {
            char role[96]; kv.GetSectionName(role,sizeof(role));
            if (StrContains(role,"asset_")==0) valid=valid && GoalPackage_CheckDependency(kv,role,root);
        } while(kv.GotoNextKey());
    }
    delete kv;
    ConVar utilityHash=FindConVar("sm_botmimic_controlled_catalog_sha256");
    if (utilityHash==null) return false;
    utilityHash.GetString(value,sizeof(value)); valid=valid && StrEqual(value,g_GoalUtilityServerHash);
    if (!valid) return false;
    g_ControlPolicyGenerationCvar.IntValue=generation;
    g_GoalPackageReady=SLBotsGoal_SetPackageHash(manifestHash,generation)>0;
    return g_GoalPackageReady;
}

public Action GoalPackage_LoadCommand(int args) {
    bool loaded=GoalPackage_Load();
    if (loaded) OpenTransport();
    PrintToServer("SL-Bots goal package loaded=%d transport=%d epoch=%d",loaded,g_Open,g_Epoch);
    return Plugin_Handled;
}

public void OnConfigsExecuted() {
    if (g_GoalPackageRootCvar==null) return;
    char root[PLATFORM_MAX_PATH]; g_GoalPackageRootCvar.GetString(root,sizeof(root));
    if (root[0] && GoalPackage_Load()) OpenTransport();
}
