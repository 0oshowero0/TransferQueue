#define _GNU_SOURCE
#include <sys/time.h>
#include <ucontext.h>
#include <stdint.h>
#include <signal.h>

static volatile sig_atomic_t pos=0;
static uintptr_t *buf;
static int cap;
static void collect(int sig, siginfo_t *info, void *ctx) {
 if(pos>=cap)return;
 buf[pos++]=(uintptr_t)((ucontext_t*)ctx)->uc_mcontext.gregs[REG_RIP];
}
void start_pc(uintptr_t *addrs, int capacity) {
 pos=0; cap=capacity; buf=addrs;
 struct sigaction handler={.sa_sigaction=collect,.sa_flags=SA_SIGINFO | SA_RESTART};
 sigemptyset(&handler.sa_mask); sigaction(SIGPROF,&handler,0);
 struct itimerval timer = {{0, 1000},{0,1000}}; setitimer(ITIMER_PROF,&timer,NULL);
}
int stop_pc() {
 struct itimerval timer={{0,0},{0,0}}; setitimer(ITIMER_PROF,&timer,NULL);
 return pos;
}
