#if defined TACTICS_PROBE
public float utWeights[4923];
#else
float utWeights[4923];
#endif

void UT_Recur(const float[] x, float[] memory)
{
    float gates[48];
    for (int i = 0; i < 48; i++)
    {
        float a = utWeights[2496+i], b = utWeights[2544+i];
        for (int j = 0; j < 36; j++) a += utWeights[i*36+j]*x[j];
        for (int j = 0; j < 16; j++) b += utWeights[1728+i*16+j]*memory[j];
        if (i < 32) gates[i] = SQ_Sigmoid(a+b);
        else
        {
            int k = i-32;
            float candidate = 2.0*SQ_Sigmoid(2.0*(a+gates[k]*b))-1.0;
            gates[i] = candidate + gates[16+k]*(memory[k]-candidate);
        }
    }
    for (int j = 0; j < 16; j++) memory[j] = gates[32+j];
}

void UT_Predict(const float[] x, const float[] memory, float[] output)
{
    float hidden[32];
    for (int i = 0; i < 32; i++)
    {
        int row = 2592+i*52;
        float a = utWeights[4256+i];
        for (int j = 0; j < 36; j++) a += utWeights[row+j]*x[j];
        for (int j = 0; j < 16; j++) a += utWeights[row+36+j]*memory[j];
        hidden[i] = a > 0.0 ? a : 0.0;
    }
    for (int i = 0; i < 19; i++)
    {
        int row = i < 5 ? 4288+i*32 : 4453+(i-5)*32;
        float a = i < 5 ? utWeights[4448+i] : utWeights[4901+i-5];
        for (int j = 0; j < 32; j++) a += utWeights[row+j]*hidden[j];
        output[i] = i > 0 && i < 5 && x[31+i] < 0.5 ? -10000.0 : a;
    }
}

float UT_RecoveryScore(const float[] x)
{
    float a;
    for (int i = 0; i < 8; i++) a += utWeights[4915+i]*x[i];
    return a;
}
