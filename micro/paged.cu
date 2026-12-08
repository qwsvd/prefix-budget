// Four warps cooperate on one query head. Each page stores
// [layers, 2, KV heads, 16 tokens, head dimension] in FP32.
extern "C" __global__ void attention(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride) {
    int row=blockIdx.x/heads, group=(blockIdx.x%heads)/(heads/groups);
    int length=positions[row]+1, tid=threadIdx.x, lane=tid%32;
    int base=(2*layer*groups+group)*16*dim;
    __shared__ float scores[1024], scratch[128];
    for(int t=tid/32;t<length;t+=4){
        const float* page=reinterpret_cast<const float*>(table[row*stride+t/16]);
        const float* key=page+base+(t%16)*dim;
        float dot=0;
        for(int d=lane;d<dim;d+=32) dot+=q[blockIdx.x*dim+d]*key[d];
        for(int s=16;s;s/=2) dot+=__shfl_down_sync(0xffffffff,dot,s);
        if(lane==0) scores[t]=dot*rsqrtf(float(dim));
    }
    __syncthreads();
    float maximum=-3.402823466e38F;
    for(int t=tid;t<length;t+=128) maximum=fmaxf(maximum,scores[t]);
    scratch[tid]=maximum;
    __syncthreads();
    for(int s=64;s;s/=2){
        if(tid<s) scratch[tid]=fmaxf(scratch[tid],scratch[tid+s]);
        __syncthreads();
    }
    maximum=scratch[0];
    __syncthreads();
    float sum=0;
    for(int t=tid;t<length;t+=128){
        scores[t]=expf(scores[t]-maximum);
        sum+=scores[t];
    }
    scratch[tid]=sum;
    __syncthreads();
    for(int s=64;s;s/=2){
        if(tid<s) scratch[tid]+=scratch[tid+s];
        __syncthreads();
    }
    if(tid<dim){
        float value=0;
        for(int t=0;t<length;++t){
            const float* page=reinterpret_cast<const float*>(table[row*stride+t/16]);
            value+=scores[t]*page[base+(groups*16+t%16)*dim+tid];
        }
        out[blockIdx.x*dim+tid]=value/scratch[0];
    }
}
