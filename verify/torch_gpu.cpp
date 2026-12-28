// Independent PyTorch competitor only. No BloodTorch code links to this file.
// Input is BloodTorch's BT01 weights and 525 batches in host memory.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/version.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cmath>

using at::Tensor;
using Clock = std::chrono::steady_clock;
constexpr int B=16, T=128, V=257, N=B*T, S=525, stride=2*N+2;

static void compare(const std::string& input, bool capture, const std::string& dest) {
    at::set_num_threads(2);
    at::accelerator::setDeviceIndex(0);
    c10::impl::VirtualGuardImpl guard(at::kCUDA);
    auto stream=guard.getStreamFromGlobalPool(at::Device(at::kCUDA,0));
    at::accelerator::setCurrentStream(stream);
    at::globalContext().setFloat32MatmulPrecision("highest");
    auto opts=at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
    std::ifstream in(input,std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    int32_t header[3];
    in.read(reinterpret_cast<char*>(header),12);
    int depth=header[1], w=header[2];
    TORCH_CHECK(header[0]==0x31305442 && (depth==2 || depth==4 || depth==6) && w==depth*32);
    auto read = [&](int count) {
        auto t=at::empty({count},at::kFloat);
        in.read(reinterpret_cast<char*>(t.data_ptr<float>()),count*4);
        return t;
    };
    auto flat=read(V*w+depth*(12*w*w+13*w)+2*w).to(opts);
    auto packets=read(S*stride).view({S,stride});
    TORCH_CHECK(in.peek()==EOF);
    std::vector<Tensor> params, first, second;
    int offset=0;
    auto add=[&](int rows,int cols=0) {
        int count=rows*(cols?cols:1);
        auto a=flat.narrow(0,offset,count).clone();
        if(cols) a=a.view({rows,cols});
        offset+=count;
        params.push_back(a.detach().set_requires_grad(true));
        first.push_back(at::zeros_like(a));
        second.push_back(at::zeros_like(a));
    };
    add(V,w);
    for(int i=0;i<depth;++i) {
        for(int j=0;j<4;++j) add(w);
        add(3*w,w); add(3*w); add(w,w); add(w);
        add(4*w,w); add(4*w); add(w,4*w); add(w);
    }
    add(w); add(w);
    TORCH_CHECK(offset==flat.numel());
    auto theta=at::arange(T,opts).unsqueeze(1)/at::pow(10000.,at::arange(0,32,2,opts)/32.);
    auto c=theta.cos(), s=theta.sin();
    auto rotate=[&](Tensor x) {
        auto a=x.slice(-1,0,32,2), b=x.slice(-1,1,32,2);
        return at::stack({a*c-b*s, a*s+b*c},-1).flatten(-2);
    };
    auto step=at::zeros({},opts);
    std::vector<Tensor> steps(params.size(),step);
    auto packet=at::empty({stride},opts);
    Tensor loss;
    std::vector<Tensor> grads;
    auto train=[&]() {
        if(!grads.empty()) at::_foreach_zero_(grads);
        auto ids=packet.narrow(0,0,2*N).to(at::kLong);
        auto h=at::embedding(params[0],ids.narrow(0,0,N).view({B,T}));
        int k=1;
        for(int i=0;i<depth;++i,k+=12) {
            auto qkv=at::linear(at::layer_norm(h,{w},params[k],params[k+1]),params[k+4],params[k+5])
                .view({B,T,3,w/32,32}).permute({2,0,3,1,4});
            auto att=at::scaled_dot_product_attention(rotate(qkv[0]),rotate(qkv[1]),qkv[2],{},0.,true);
            h=h+at::linear(att.transpose(1,2).reshape({B,T,w}),params[k+6],params[k+7]);
            auto v=at::layer_norm(h,{w},params[k+2],params[k+3]);
            h=h+at::linear(at::gelu(at::linear(v,params[k+8],params[k+9])),params[k+10],params[k+11]);
        }
        auto logits=at::matmul(at::layer_norm(h,{w},params[k],params[k+1]),params[0].t());
        loss=at::cross_entropy_loss(logits.flatten(0,1),ids.narrow(0,N,N));
        loss.backward();
        at::NoGradGuard noGrad;
        if(grads.empty()) for(auto& t:params) grads.push_back(t.grad());
        auto total=at::stack(at::_foreach_norm(grads)).norm();
        at::_foreach_mul_(grads,at::clamp_max((total+1.e-6).reciprocal(),1.));
        step.add_(1);
        at::_fused_adamw_(params,grads,first,second,{},steps,0.003,0.9,0.95,0.05,1.e-8,false,false);
    };
    std::cout<<"LibTorch "<<TORCH_VERSION<<" device=cuda:0 mode="<<(capture?"graph":"eager")
             <<" parameters="<<offset<<" batch=16 context=128 fp32"<<std::endl;
    at::cuda::CUDAGraph graph;
    Clock::time_point start;
    for(int i=1;i<=S;++i) {
        if(i>25 && (i-26)%100==0) start=Clock::now();
        packet.copy_(packets[i-1]);
        if(capture && i==11) {
            graph.capture_begin();
            train();
            graph.capture_end();
        }
        if(capture && i>=11) graph.replay();
        else train();
        auto value=loss.item<float>();
        TORCH_CHECK(std::isfinite(value));
        if(i>25 && (i-25)%100==0) {
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/100;
            std::cout<<"step="<<i<<" loss="<<value<<" ms_per_step="<<ms<<std::endl;
        } else if(i==1 || i==25) std::cout<<"step="<<i<<" loss="<<value<<std::endl;
    }
    TORCH_CHECK(step.item<float>()==S);
    std::ofstream out(dest,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<char*>(header),12);
    for(auto& a:params) {
        auto cpu=a.detach().contiguous().cpu();
        out.write(reinterpret_cast<char*>(cpu.data_ptr<float>()),cpu.numel()*4);
    }
    out.close();
    std::cout<<"updates="<<S<<" checkpoint="<<dest<<std::endl;
}

int main(int argc,char** argv) {
    try {
        if(argc!=4 || (std::string(argv[2])!="eager" && std::string(argv[2])!="graph")
           || std::ifstream(argv[3]).good()) throw std::runtime_error("expected fixture, graph|eager and fresh checkpoint");
        compare(argv[1],std::string(argv[2])=="graph",argv[3]);
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
