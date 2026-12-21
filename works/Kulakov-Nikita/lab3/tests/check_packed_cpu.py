"""Host emulation of tile loading and per-thread output (not a CUDA test)."""

import re
import subprocess
import tempfile
from pathlib import Path

PREFIX = r"""#include <cmath>
#include <cstdint>
#include <vector>
#include <iostream>
#include <random>
#include <algorithm>
#include <cassert>
#define __device__
#define __global__
#define __forceinline__ inline
struct Index { int x=0,y=0; };
Index blockIdx, threadIdx, blockDim;
"""
HARNESS = r"""template<int B> void verify(int w, int h, std::mt19937 &rng) {
  std::vector<unsigned char> in(w*h+8), reference(w*h, 0), direct(w*h+8, 0xAA), opted(w*h+8, 0xAA);
  for (int i=0; i<w*h; ++i) in[i]=rng()%256;
  for(int y=1;y<h-1;++y) for(int x=1;x<w-1;++x) {
    int n=y*w+x;
    reference[n]=MakeSobelPixel(in[n-w-1],in[n-w],in[n-w+1],in[n-1],in[n+1],in[n+w-1],in[n+w],in[n+w+1]);
  }
  constexpr int rows=B*B/32;
  for(int y=0;y<h;y+=rows) for(int x=0;x<w;x+=128) {
    std::vector<PixelWord> tile((rows+2)*34, 0xDEADBEEF);
    for(int t=0;t<B*B;++t) LoadPackedTile<B>(in.data(),w,h,tile.data(),x,y,t);
    for(int r=0;r<rows+2;++r) for(int c=0;c<34;++c) {
      auto pixel=[&](int px,int py)->PixelWord { return px>=0&&px<w&&py>=0&&py<h?in[py*w+px]:0; };
      PixelWord expected=0;
      if(c==0) expected=pixel(x-1,y+r-1)<<24;
      else if(c==33) expected=pixel(x+128,y+r-1);
      else for(int i=0;i<4;++i) expected|=pixel(x+(c-1)*4+i,y+r-1)<<(8*i);
      assert(tile[r*34+c]==expected);
    }
    for(int t=0;t<B*B;++t) {
      FinishPackedTile<false>(direct.data(),w,h,tile.data(),x,y,t);
      FinishPackedTile<true>(opted.data(),w,h,tile.data(),x,y,t);
    }
  }
  assert(std::equal(reference.begin(),reference.end(),direct.begin()));
  assert(std::equal(reference.begin(),reference.end(),opted.begin()));
  for(int i=w*h;i<w*h+8;++i) { assert(direct[i]==0xAA); assert(opted[i]==0xAA); }
}
int main() {
  std::mt19937 rng(42);
  int count=0;
  for(int w: {1,2,3,4,5,7,8,9,15,16,17,31,32,33,127,128,129,130,131,255,256,257,639,640})
    for(int h: {1,2,3,4,7,8,9,31,32,33,63,64,65}) {
      verify<8>(w,h,rng);verify<16>(w,h,rng);verify<32>(w,h,rng); count+=3;
    }
  std::cout<<count<<" block/image configurations: both packed variants match reference.\n";
}
"""

source = (Path(__file__).resolve().parents[1] / "src/main.cu").read_text()
start = re.search(
    r"__device__\s+__forceinline__\s+unsigned\s+char\s+MakeSobelMagnitude",
    source,
).start()
end_match = re.search(
    r"template\s*<int B>\s+__global__\s+void\s+__launch_bounds__",
    source[start:],
)
end = start + end_match.start()
with tempfile.TemporaryDirectory() as directory:
    cpp = Path(directory) / "verify.cpp"
    binary = Path(directory) / "verify"
    cpp.write_text(PREFIX + source[start:end] + HARNESS)
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-fsanitize=undefined", str(cpp), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
