float mdModel[11857], mdS[96], mdC[32][32];
int mdLegal[32], mdBatch[8];
bool mdReady;
int mdMap[74000];
int mdRoutes[800][9], mdRouteCount;
char mdVariant[800][36], mdPath[800][260];

bool MD_Finite(float x)
{
    return (view_as<int>(x) & 0x7F800000) != 0x7F800000;
}

bool MD_ReadAsset(File f, int index, int size)
{
    static const int expected[] = {0x708a2fdf, 0x4bd4ab9a, 0x9542dd80, 0x3cb9fed1, 0xd7fa55a1, 0x4aeaa708, 0x00e10046, 0xfcc64645, 0x0da35b1b, 0xabcb5797, 0xa0499f1b, 0xd57dac4d, 0x275f999d, 0x28ea9b95, 0xac5448c6, 0xac7ad08a, 0xa5528c47, 0x3aef436b, 0x157bba8c, 0x4e2a771d, 0x3eecb8fe, 0x80abb11c, 0x293f3170, 0x54542c6b};
    int head[37];
    if (f.Read(head, 37, 4) != 37 || head[0] != 0x31444D53 || head[1] != 1
        || head[2] != index || head[3] != size - 148 || head[3] < 1 || head[3] > 296000)
        return false;
    for (int i = 0; i < 24; i++)
        if (head[5+i] != expected[i]) return false;
    for (int i = 0; i < 8; i++)
    {
        if (index && head[29+i] != mdBatch[i]) return false;
        mdBatch[i] = head[29+i];
    }
    int crc = -1, value;
    for (int i = 0; i < head[3]; i++)
    {
        if (!f.ReadUint8(value)) return false;
        crc ^= value;
        for (int j = 0; j < 8; j++)
            crc = (crc >>> 1) ^ ((crc & 1) ? 0xEDB88320 : 0);
    }
    if (~crc != head[4] || !f.Seek(148, SEEK_SET)) return false;
    if (index == 2)
    {
        if (!f.ReadInt32(mdRouteCount) || mdRouteCount < 0 || mdRouteCount > 800
            || head[3] != 4+332*mdRouteCount) return false;
        for (int r = 0; r < mdRouteCount; r++)
        {
            if (f.Read(mdRoutes[r], 9, 4) != 9 || f.ReadString(mdVariant[r], 36, 36) != 36
                || f.ReadString(mdPath[r], 260, 260) != 260) return false;
            if (mdRoutes[r][0] <= 0 || mdRoutes[r][1] < 2 || mdRoutes[r][1] > 3
                || mdRoutes[r][2] < 0 || mdRoutes[r][2] >= 4 || mdRoutes[r][3] < 0 || mdRoutes[r][3] >= 14
                || mdRoutes[r][4] <= 0 || mdRoutes[r][4] >= 16384 || mdRoutes[r][5] < 0
                || mdRoutes[r][6] <= 0 || mdRoutes[r][7] < 0 || mdRoutes[r][8] <= mdRoutes[r][7]
                || mdRoutes[r][8] > 23040 || mdPath[r][259] != 0 || mdVariant[r][35] != 0) return false;
        }
        return true;
    }
    if (index == 1)
    {
        if (head[3] % 4 != 0 || f.Read(mdMap, head[3]/4, 4) != head[3]/4) return false;
        return mdMap[0] == 14 && mdMap[1] > 0 && mdMap[1] <= 4096
            && head[3] == 4*(72 + 18*mdMap[1]);
    }
    static const int dims[] = {96,64,64,32,32,32,32,16,48,32,32,1};
    for (int i = 0; i < sizeof(dims); i++)
        if (!f.ReadInt32(value) || value != dims[i]) return false;
    if (head[3] != 48 + sizeof(mdModel)*4 || f.Read(mdModel, sizeof(mdModel), 4) != sizeof(mdModel))
        return false;
    for (int i = 0; i < sizeof(mdModel); i++)
        if (!MD_Finite(mdModel[i])) return false;
    for (int i = 0; i < 128; i++)
    {
        float mask = mdModel[i*3+2];
        if (mask < -1.0 || mask >= (i < 96 ? 96.0 : 32.0) || mdModel[i*3+1] <= 0.0) return false;
    }
    return true;
}

float mdColumns[11824];

void MD_Transpose(int pos, int width, int height)
{
    for (int i = 0; i < height; i++)
        for (int j = 0; j < width; j++)
            mdColumns[pos+j*height+i] = mdModel[pos+i*width+j];
}

void MD_PrepareWeights()
{
    MD_Transpose(384, 96, 64);
    MD_Transpose(6592, 64, 32);
    MD_Transpose(8672, 32, 32);
    MD_Transpose(9728, 32, 16);
    MD_Transpose(10256, 48, 32);
}

#if defined MD_TRAIN
bool mdHasHistory;
float mdHistory[11857], mdHistoryColumns[11824];
#if !defined MD_SQUAD
int mdHistoryBatch[8];
#endif
#endif

bool MD_LoadBundle()
{
    mdReady = false;
    static const char names[][] = {"model", "map", "utility"};
    char path[PLATFORM_MAX_PATH], map[64];
    GetCurrentMap(map, sizeof(map));
    if (!StrEqual(map, "de_mirage")) return false;
#if defined MD_TRAIN
    BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/history.bin");
    mdHasHistory = FileExists(path);
    if (mdHasHistory)
    {
        File history = OpenFile(path, "rb");
        if (!history) return false;
        bool valid = MD_ReadAsset(history, 0, FileSize(path));
        delete history;
        if (!valid) return false;
        MD_PrepareWeights();
        mdHistory = mdModel;
        mdHistoryColumns = mdColumns;
#if !defined MD_SQUAD
        mdHistoryBatch = mdBatch;
#endif
    }
#endif
    for (int i = 0; i < 3; i++)
    {
        BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/%s.bin", names[i]);
        File f = OpenFile(path, "rb");
        if (!f) return false;
        bool ok = MD_ReadAsset(f, i, FileSize(path));
        delete f;
        if (!ok) return false;
    }
    MD_PrepareWeights();
#if defined MD_TRAIN
    if (mdHasHistory)
        for (int j = 0; j < 384; j++)
            if (mdHistory[j] != mdModel[j]) return false;
#endif
#if defined MD_SQUAD
    if (mdHasHistory || !SQ_Init()) return false;
#endif
    mdReady = true;
    return true;
}

void MD_Normalize(const float[] src, float[] dst, int count, int base)
{
    for (int i = 0; i < count; i++)
    {
        int pos = (base+i)*3;
        int mask = RoundToNearest(mdModel[pos+2]);
        dst[i] = (mask >= 0 && src[mask] <= 0.0) ? 0.0 : (src[i]-mdModel[pos])*mdModel[pos+1];
    }
}

void MD_Accumulate(const float[] columns, const float[] src, float[] dst, int width, int height, int pos)
{
    for (int j = 0; j < width; j++)
    {
        float x = src[j];
        if (x == 0.0) continue;
        int base = pos+j*height;
        for (int i = 0; i < height; i += 8)
        {
            dst[i+0] += x*columns[base+i+0];
            dst[i+1] += x*columns[base+i+1];
            dst[i+2] += x*columns[base+i+2];
            dst[i+3] += x*columns[base+i+3];
            dst[i+4] += x*columns[base+i+4];
            dst[i+5] += x*columns[base+i+5];
            dst[i+6] += x*columns[base+i+6];
            dst[i+7] += x*columns[base+i+7];
        }
    }
}

void MD_Dense(const float[] weights, const float[] columns, const float[] src, float[] dst, int width, int height, int pos)
{
    int bias = pos + width * height;
    for (int i = 0; i < height; i++) dst[i] = weights[bias+i];
    MD_Accumulate(columns, src, dst, width, height, pos);
    for (int i = 0; i < height; i++)
        if (dst[i] < 0.0) dst[i] = 0.0;
}

bool MD_ScoreWeights(const float[] weights, const float[] columns, int count, float scores[32])
{
    if (!mdReady || count < 1 || count > 32) return false;
    float x[96], hidden[64], state[32], shared[32], candidate[16];
    MD_Normalize(mdS, x, 96, 0);
    MD_Dense(weights, columns, x, hidden, 96, 64, 384);
    MD_Dense(weights, columns, hidden, state, 64, 32, 6592);
    for (int j = 0; j < 32; j++) shared[j] = weights[11792+j];
    MD_Accumulate(columns, state, shared, 32, 32, 10256);
    bool anyLegal;
    for (int i = 0; i < count; i++)
    {
        scores[i] = 0.0;
        if (!mdLegal[i]) continue;
        anyLegal = true;
        MD_Normalize(mdC[i], x, 32, 96);
        MD_Dense(weights, columns, x, hidden, 32, 32, 8672);
        MD_Dense(weights, columns, hidden, candidate, 32, 16, 9728);
        for (int j = 0; j < 32; j++) hidden[j] = shared[j];
        MD_Accumulate(columns, candidate, hidden, 16, 32, 11280);
        float output = weights[11856];
        for (int j = 0; j < 32; j++)
            if (hidden[j] > 0.0) output += hidden[j]*weights[11824+j];
        if (!MD_Finite(output)) return false;
        scores[i] = output;
    }
    return anyLegal;
}

bool MD_Score(int count, float scores[32])
{
    return MD_ScoreWeights(mdModel, mdColumns, count, scores);
}
