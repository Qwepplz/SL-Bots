#pragma semicolon 1
#pragma newdecls required
#include <sourcemod>
#include <sdktools>
#include <navmesh>

public Plugin myinfo = {
    name = "SL-Bots read-only Nav export", author = "SL-Bots",
    description = "Exports provider geometry without writing game state", version = "4.0"
};

public void OnPluginStart() {
    RegAdminCmd("sm_slbots_nav_export", ExportNav, ADMFLAG_ROOT, "sm_slbots_nav_export <absolute-json-output>");
}

void EscapeJson(const char[] source, char[] output, int length) {
    int cursor = 0;
    for (int i=0; source[i] != 0 && cursor < length-3; i++) {
        int ch = source[i];
        if (ch == '"' || ch == '\\') output[cursor++] = '\\';
        if (ch >= 32) output[cursor++] = ch;
    }
    output[cursor] = 0;
}

public Action ExportNav(int client, int args) {
    if (args != 1 || !NavMesh_Exists() || FloatAbs(GetTickInterval()-1.0/128.0)>0.0000001) {
        ReplyToCommand(client, "Nav provider unavailable or output path missing.");
        return Plugin_Handled;
    }
    char map[64], output[PLATFORM_MAX_PATH];
    GetCurrentMap(map, sizeof(map)); GetCmdArg(1, output, sizeof(output));
    if (!StrEqual(map, "de_mirage")) {
        ReplyToCommand(client, "Only de_mirage is authorized."); return Plugin_Handled;
    }
    ArrayList areas = new ArrayList();
    ArrayStack stack = new ArrayStack();
    StringMap seen = new StringMap();
    for (int x=0; x<NavMesh_GetGridSizeX(); x++) {
        for (int y=0; y<NavMesh_GetGridSizeY(); y++) {
            NavMesh_GetAreasOnGrid(stack,x,y);
            while (!stack.Empty) {
                int area = stack.Pop(); int id = NavMeshArea_GetID(area);
                char key[16]; IntToString(id,key,sizeof(key)); int ignored;
                if (!seen.GetValue(key,ignored)) { seen.SetValue(key,1); areas.Push(area); }
            }
        }
    }
    File file = OpenFile(output,"w");
    if (file == null || areas.Length == 0) {
        delete file; delete areas; delete stack; delete seen;
        ReplyToCommand(client,"Cannot export provider graph."); return Plugin_Handled;
    }
    file.WriteLine("{\"schema\":\"nav-provider-export-v4\",\"map\":\"%s\",\"provider_magic\":%u,\"provider_version\":%d,\"server_tickrate\":128,\"tick_interval\":%.9f,\"geometry_method\":\"player-hull-ground-step18-v2\",\"areas\":[",
                   map,NavMesh_GetMagicNumber(),NavMesh_GetVersion(),GetTickInterval());
    for (int i=0; i<areas.Length; i++) {
        int area = areas.Get(i); float center[3], low[3], high[3]; char place[128], escaped[256];
        if (!NavMeshArea_GetCenter(area,center) || !NavMeshArea_GetExtentLow(area,low) || !NavMeshArea_GetExtentHigh(area,high)) {
            delete file; delete areas; delete stack; delete seen;
            ReplyToCommand(client,"Provider center failed; partial file is invalid."); return Plugin_Handled;
        }
        NavMeshArea_GetPlace(area,place,sizeof(place)); EscapeJson(place,escaped,sizeof(escaped));
        float probe[3]; for (int n=0;n<3;n++) probe[n]=center[n];
        int flags=NavMeshArea_GetFlags(area);
        bool standable=GroundedPoint(probe,(flags & NAV_MESH_CROUCH)!=0);
        if (standable) for (int n=0;n<3;n++) center[n]=probe[n];
        file.WriteLine("%s{\"id\":%d,\"center\":[%.6f,%.6f,%.6f],\"bounds_min\":[%.6f,%.6f,%.6f],\"bounds_max\":[%.6f,%.6f,%.6f],\"center_standable\":%s,\"place\":\"%s\",\"flags\":%d}",
            i ? "," : "",NavMeshArea_GetID(area),center[0],center[1],center[2],low[0],low[1],low[2],high[0],high[1],high[2],standable ? "true" : "false",escaped,flags);
    }
    file.WriteLine("],\"edges\":[");
    bool first = true;
    StringMap edgeSeen = new StringMap();
    for (int i=0; i<areas.Length; i++) {
        int area = areas.Get(i);
        for (int direction=0; direction<NAV_DIR_COUNT; direction++) {
            NavMeshArea_GetAdjacentList(stack,area,direction);
            while (!stack.Empty) {
                int next = stack.Pop(); float portal[3], halfWidth;
                if (!NavMeshArea_ComputePortal(area,next,direction,portal,halfWidth)) continue;
                char key[40]; Format(key,sizeof(key),"%d:%d",NavMeshArea_GetID(area),NavMeshArea_GetID(next));
                int ignored; if (edgeSeen.GetValue(key,ignored)) continue; edgeSeen.SetValue(key,1);
                float dz = NavMeshArea_GetZ(next,portal)-NavMeshArea_GetZ(area,portal);
                int flags = NavMeshArea_GetFlags(next);
                char kind[12]; bool verified = true;
                if (dz > 18.0 || (flags & NAV_MESH_JUMP)) { strcopy(kind,sizeof(kind),"jump"); verified=false; }
                else if (dz < -18.0) { strcopy(kind,sizeof(kind),"drop"); verified=false; }
                else {
                    strcopy(kind,sizeof(kind),(flags & NAV_MESH_CROUCH) ? "crouch" : "walk");
                    verified=PortalHullClear(area,next,direction,portal,(flags & NAV_MESH_CROUCH)!=0);
                }
                file.WriteLine("%s{\"from\":%d,\"to\":%d,\"portal\":[%.6f,%.6f,%.6f],\"half_width\":%.6f,\"kind\":\"%s\",\"verified\":%s}",
                    first ? "" : ",",NavMeshArea_GetID(area),NavMeshArea_GetID(next),
                    portal[0],portal[1],portal[2],halfWidth,kind,verified ? "true" : "false");
                first=false;
            }
        }
    }
    for (int i=0; i<areas.Length; i++) {
        int area = areas.Get(i);
        for (int direction=0; direction<NAV_LADDER_DIR_COUNT; direction++) {
            NavMeshArea_GetLadderList(stack,area,direction);
            while (!stack.Empty) {
                int ladder = stack.Pop(); float portal[3]; int targets[4];
                for (int n=0; n<4; n++) targets[n]=-1;
                if (direction == NAV_LADDER_DIR_UP) {
                    NavMeshLadder_GetBottom(ladder,portal);
                    targets[0]=view_as<int>(NavMeshLadder_GetTopForwardArea(ladder));
                    targets[1]=view_as<int>(NavMeshLadder_GetTopLeftArea(ladder));
                    targets[2]=view_as<int>(NavMeshLadder_GetTopRightArea(ladder));
                    targets[3]=view_as<int>(NavMeshLadder_GetTopBehindArea(ladder));
                } else {
                    NavMeshLadder_GetTop(ladder,portal);
                    targets[0]=view_as<int>(NavMeshLadder_GetBottomArea(ladder));
                }
                for (int n=0; n<4; n++) {
                    if (targets[n]<0) continue;
                    int next=targets[n]; char key[40];
                    Format(key,sizeof(key),"%d:%d",NavMeshArea_GetID(area),NavMeshArea_GetID(next));
                    int ignored; if (edgeSeen.GetValue(key,ignored)) continue; edgeSeen.SetValue(key,1);
                    file.WriteLine("%s{\"from\":%d,\"to\":%d,\"portal\":[%.6f,%.6f,%.6f],\"half_width\":%.6f,\"kind\":\"ladder\",\"verified\":false}",
                        first ? "" : ",",NavMeshArea_GetID(area),NavMeshArea_GetID(next),
                        portal[0],portal[1],portal[2],NavMeshLadder_GetWidth(ladder)/2.0);
                    first=false;
                }
            }
        }
    }
    file.WriteLine("]}"); file.Flush();
    ReplyToCommand(client,"Exported %d areas; unverified special edges stay unavailable.",areas.Length);
    delete file; delete edgeSeen; delete areas; delete stack; delete seen;
    return Plugin_Handled;
}


public bool StaticHullFilter(int entity, int contentsMask, any data) {
    return entity == 0 || entity > MaxClients;
}

bool HullClear(const float start[3], const float end[3], bool crouched) {
    float mins[3] = {-16.0,-16.0,0.0}, maxs[3] = {16.0,16.0,72.0};
    if (crouched) maxs[2]=54.0;
    Handle trace=TR_TraceHullFilterEx(start,end,mins,maxs,MASK_PLAYERSOLID,StaticHullFilter);
    bool clear=!TR_StartSolid(trace) && !TR_AllSolid(trace) && !TR_DidHit(trace);
    delete trace; return clear;
}

bool PortalHullClear(int area, int next, int direction, const float portal[3], bool crouched) {
    float start[3], end[3];
    for (int i=0;i<3;i++) { start[i]=portal[i]; end[i]=portal[i]; }
    int axis=(direction==NAV_DIR_NORTH || direction==NAV_DIR_SOUTH) ? 1 : 0;
    float sign=(direction==NAV_DIR_NORTH || direction==NAV_DIR_WEST) ? -1.0 : 1.0;
    start[axis]-=sign*17.0; end[axis]+=sign*17.0;
    start[2]=NavMeshArea_GetZ(area,start); end[2]=NavMeshArea_GetZ(next,end);
    if (!GroundedPoint(start,crouched) || !GroundedPoint(end,crouched)) return false;
    if (HullClear(start,end,crouched)) return true;
    float raisedStart[3], raisedEnd[3];
    for (int i=0;i<3;i++) { raisedStart[i]=start[i]; raisedEnd[i]=end[i]; }
    raisedStart[2]+=18.0; raisedEnd[2]+=18.0;
    return HullClear(start,raisedStart,crouched) && HullClear(raisedStart,raisedEnd,crouched)
        && HullClear(raisedEnd,end,crouched);
}

bool GroundedPoint(float point[3], bool crouched) {
    float start[3], end[3], mins[3]={-16.0,-16.0,0.0}, maxs[3]={16.0,16.0,72.0};
    if (crouched) maxs[2]=54.0;
    for (int i=0;i<3;i++) { start[i]=point[i]; end[i]=point[i]; }
    start[2]+=18.0; end[2]-=18.0;
    Handle trace=TR_TraceHullFilterEx(start,end,mins,maxs,MASK_PLAYERSOLID,StaticHullFilter);
    float normal[3]; TR_GetPlaneNormal(trace,normal);
    bool grounded=!TR_StartSolid(trace) && !TR_AllSolid(trace) && TR_DidHit(trace) && normal[2]>=0.7;
    if (grounded) { TR_GetEndPosition(point,trace); point[2]+=0.1; }
    delete trace; return grounded;
}
