// Four warps cooperate on one query head. Each page stores
// [layers, 2, KV heads, 16 tokens, head dimension] in FP32.
template<bool append>
__device__ void compute(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride,
    const float* new_key, const float* new_value) {
    int row=blockIdx.x/heads, group=(blockIdx.x%heads)/(heads/groups);
    int length=positions[row]+1, tid=threadIdx.x, lane=tid%32;
    int base=(2*layer*groups+group)*16*dim;
    int input=(row*groups+group)*dim;
    // One CTA owns the write for each KV group. All CTAs read the newest
    // position from the input tensors, avoiding cross-CTA synchronization.
    if(append && blockIdx.x%(heads/groups)==0 && tid<dim){
        int last=length-1;
        float* page=reinterpret_cast<float*>(table[row*stride+last/16]);
        int offset=base+(last%16)*dim+tid;
        page[offset]=new_key[input+tid];
        page[offset+groups*16*dim]=new_value[input+tid];
    }
    __shared__ float scores[1024], scratch[128];
    for(int t=tid/32;t<length;t+=4){
        const float* page=reinterpret_cast<const float*>(table[row*stride+t/16]);
        const float* key=page+base+(t%16)*dim;
        if(append && t==length-1) key=new_key+input;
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
            const float* values=page+base+(groups*16+t%16)*dim;
            if(append && t==length-1) values=new_value+input;
            value+=scores[t]*values[tid];
        }
        out[blockIdx.x*dim+tid]=value/scratch[0];
    }
}

extern "C" __global__ void attention(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride) {
    compute<false>(q,table,positions,out,layer,heads,groups,dim,stride,nullptr,nullptr);
}

extern "C" __global__ void append_attention(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride,
    const float* key, const float* value) {
    compute<true>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
}
