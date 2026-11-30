// SIMD throughput probe: independent EOR / CNT in Q (128-bit) and D (64-bit) form, 12 independent chains,
// clock calibrated with a dependent integer add chain (1 add per cycle). Prints ops per cycle.
#define _GNU_SOURCE
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define N 20000000L
#define R12(op) op(v0) op(v1) op(v2) op(v3) op(v4) op(v5) op(v6) op(v7) op(v8) op(v9) op(v10) op(v11)
#define EORQ(r) "eor " #r ".16b, " #r ".16b, v31.16b\n"
#define EORD(r) "eor " #r ".8b, " #r ".8b, v31.8b\n"
#define CNTQ(r) "cnt " #r ".16b, " #r ".16b\n"
#define CNTD(r) "cnt " #r ".8b, " #r ".8b\n"
#define ADDQ(r) "add " #r ".16b, " #r ".16b, v31.16b\n"
#define LOOP(name, body) static double name(void){ double t=now(); long n=N; \
  __asm__ volatile("1:\n" body body "subs %0,%0,#1\n b.ne 1b\n" : "+r"(n) :: "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v31","cc"); \
  return now()-t; }
LOOP(eorq, R12(EORQ)) LOOP(eord, R12(EORD)) LOOP(cntq, R12(CNTQ)) LOOP(cntd, R12(CNTD)) LOOP(addq, R12(ADDQ))
static double chain(void){ double t=now(); long n=N*24, x=0;
  __asm__ volatile("1:\n add %1,%1,#1\n add %1,%1,#1\n add %1,%1,#1\n add %1,%1,#1\n subs %0,%0,#4\n b.ne 1b\n" : "+r"(n), "+r"(x) :: "cc");
  return now()-t; }
int main(int argc,char**argv){
  cpu_set_t s; CPU_ZERO(&s); CPU_SET(atoi(argv[1]),&s); double t0=now();
  while(sched_setaffinity(0,sizeof s,&s)!=0){ if(now()-t0>5){puts("pin failed");return 1;} }
  for(int w=0;w<3;w++) chain();
  double best[6]={1e9,1e9,1e9,1e9,1e9,1e9};
  for(int r=0;r<5;r++){ double v[6]={chain(),eorq(),eord(),cntq(),cntd(),addq()}; for(int i=0;i<6;i++) if(v[i]<best[i]) best[i]=v[i]; }
  double ghz = (N*24.0)/best[0]/1e9;   // dependent adds: 1 per cycle
  const char* nm[6]={"","EOR.16b","EOR.8b","CNT.16b","CNT.8b","ADD.16b"};
  printf("cpu%s clock %.3f GHz (from dependent add chain)\n", argv[1], ghz);
  for(int i=1;i<6;i++) printf("  %-8s %.2f ops/cycle\n", nm[i], (N*24.0)/(best[i]*ghz*1e9));
  return 0; }
