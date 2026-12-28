// Optional, independent CPU parity test. Never linked into BloodTorch.
// Recreate the base model from Um model.py with native ATen and autograd.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

using at::Tensor;
constexpr int T = 128, V = 257, B = 2;

static Tensor rotate(const Tensor& x) {
    auto theta = at::arange(T, at::kFloat).unsqueeze(1) /
                 at::pow(10000., at::arange(0,32,2,at::kFloat)/32.);
    auto a = x.slice(-1,0,32,2), b = x.slice(-1,1,32,2);
    return at::stack({a*theta.cos()-b*theta.sin(),a*theta.sin()+b*theta.cos()},-1).flatten(-2);
}

static void verify(int depth) {
    const int w = depth*32;
    std::ifstream file("case"+std::to_string(depth)+".bin",std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    auto read = [&](int64_t count) {
        auto t = at::empty({count},at::kFloat);
        file.read(reinterpret_cast<char*>(t.data_ptr<float>()),count*4);
        return t;
    };
    auto check = [&](const char* name,const Tensor& value,double tol) {
        auto ref = read(value.numel());
        double err = (ref-value.detach().reshape(-1)).abs().max().item<double>();
        std::cout << ' ' << name << "_max_abs=" << err;
        if (!(err < tol)) throw std::runtime_error(name);
    };
    auto p = read(V*w+depth*(12*w*w+13*w)+2*w).set_requires_grad(true);
    auto x = read(B*T).to(at::kLong).view({B,T});
    auto y = read(B*T).to(at::kLong);
    int64_t off=0;
    auto take = [&](int n) { auto t=p.narrow(0,off,n); off+=n; return t; };
    auto linear = [&](Tensor h,int in,int out) {
        auto weight = take(in*out).view({out,in});
        return at::linear(h,weight,take(out));
    };
    auto table=take(V*w).view({V,w});
    auto h=at::embedding(table,x);
    for (int i=0; i<depth; ++i) {
        auto n1=take(w), b1=take(w), n2=take(w), b2=take(w);
        auto qkv=linear(at::layer_norm(h,{w},n1,b1),w,3*w)
                    .view({B,T,3,w/32,32}).permute({2,0,3,1,4});
        auto att=at::scaled_dot_product_attention(rotate(qkv[0]),rotate(qkv[1]),qkv[2],{},0.,true);
        h=h+linear(att.transpose(1,2).reshape({B,T,w}),w,w);
        h=h+linear(at::gelu(linear(at::layer_norm(h,{w},n2,b2),w,4*w)),4*w,w);
    }
    auto n=take(w), b=take(w);
    auto logits=at::matmul(at::layer_norm(h,{w},n,b),table.t());
    auto loss=at::cross_entropy_loss(logits.flatten(0,1),y);
    loss.backward();
    std::cout << "layers=" << depth << " params=" << off << " loss=" << loss.item<float>();
    check("logit",logits,0.00005);
    check("loss",loss,0.00001);
    check("gradient",p.grad(),0.00005);
    if (off!=p.numel() || file.peek()!=EOF) throw std::runtime_error("length");
    std::cout << " PASS" << std::endl;
}

int main() {
    try {
        at::set_num_threads(2);
        for (int layers : {2,4,6}) verify(layers);
    } catch (const std::exception& e) {
        std::cerr << " failed: " << e.what() << std::endl;
        return 1;
    }
}
