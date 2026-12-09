// Four warps cooperate on one query head. Each page stores
// [layers, 2, KV heads, 16 tokens, head dimension] in FP32.
template<bool append, int fixed_dim=0, bool tiled=false>
__device__ void compute(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride,
    const float* new_key, const float* new_value) {
    constexpr bool parallel=fixed_dim!=0;
    if(parallel) dim=fixed_dim;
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
    // Resolve the page table once per head, before either scan.
    __shared__ unsigned long long addresses[64];
    if(parallel){
        if(tid<(length+15)/16) addresses[tid]=table[row*stride+tid];
        __syncthreads();
    }
    if(tiled && length>=128){
        // Sixteen eight-lane teams cover one page per iteration.
        // Keep the query slice in registers across all pages.
        int col=tid%8;
        float query[8];
        #pragma unroll
        for(int i=0;i<8;i++) query[i]=q[blockIdx.x*64+col+8*i];
        for(int t=tid/8;t<length;t+=16){
            const float* page=reinterpret_cast<const float*>(addresses[t/16]);
            const float* key=t==length-1 ? new_key+input : page+base+(t%16)*64;
            float dot=0;
            #pragma unroll
            for(int i=0;i<8;i++) dot+=query[i]*key[col+8*i];
            unsigned mask=0xffu<<((lane/8)*8);
            for(int d=4;d;d/=2) dot+=__shfl_down_sync(mask,dot,d,8);
            if(col==0) scores[t]=dot*0.125f;
        }
    }else
    for(int t=tid/32;t<length;t+=4){
        const float* page=reinterpret_cast<const float*>(parallel ? addresses[t/16] : table[row*stride+t/16]);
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
    // Split the value scan over four warps. Keep short rows on the
    // original path to avoid a barrier and a shared-memory reduction.
    if(parallel && length>=128){
        __shared__ float partial[4][128];
        int warp=tid/32;
        float acc[4]={};
        if(tiled){
            // Load four value rows per warp from each complete historical page.
            int last_page=(length-1)/16;
            for(int p=0;p<last_page;p++){
                const float* v=reinterpret_cast<const float*>(addresses[p])+base+groups*16*64;
                #pragma unroll
                for(int j=0;j<4;j++){
                    int r=warp+4*j;
                    float weight=scores[p*16+r];
                    acc[0]+=weight*v[r*64+lane];
                    acc[1]+=weight*v[r*64+lane+32];
                }
            }
        }
        #pragma unroll 4
        for(int t=(tiled ? ((length-1)/16)*16 : 0)+warp;t<length;t+=4){
            const float* page=reinterpret_cast<const float*>(parallel ? addresses[t/16] : table[row*stride+t/16]);
            const float* values=page+base+(groups*16+t%16)*dim;
            if(append && t==length-1) values=new_value+input;
            #pragma unroll
            for(int i=0;i<4;++i){
                int d=lane+32*i;
                if(d<dim) acc[i]+=scores[t]*values[d];
            }
        }
        #pragma unroll
        for(int i=0;i<4;++i) partial[warp][lane+32*i]=acc[i];
        __syncthreads();
        if(tid<dim){
            float a=partial[0][tid]+partial[1][tid];
            float b=partial[2][tid]+partial[3][tid];
            out[blockIdx.x*dim+tid]=(a+b)/scratch[0];
        }
        return;
    }
    if(tid<dim){
        float value=0;
        for(int t=0;t<length;++t){
            const float* page=reinterpret_cast<const float*>(parallel ? addresses[t/16] : table[row*stride+t/16]);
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

extern "C" __global__ void parallel_attention(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride,
    const float* key, const float* value) {
    if(dim==64) compute<true,64>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
    else if(dim==128) compute<true,128>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
    else compute<true>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
}

extern "C" __global__ void tiled_attention(const float* q, const unsigned long long* table,
    const int* positions, float* out, int layer, int heads, int groups, int dim, int stride,
    const float* key, const float* value) {
    if(dim==64) compute<true,64,true>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
    else if(dim==128) compute<true,128>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
    else compute<true>(q,table,positions,out,layer,heads,groups,dim,stride,key,value);
}
