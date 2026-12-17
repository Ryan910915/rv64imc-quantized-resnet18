/* A freestanding compiler may still emit calls to these. */
#include <stddef.h>
void *memcpy(void *d,const void *s,size_t n){ char *a=d; const char *b=s; while(n--) *a++=*b++; return d; }
void *memset(void *d,int v,size_t n){ char *a=d; while(n--) *a++=(char)v; return d; }
void *memmove(void *d,const void *s,size_t n){ char *a=d; const char *b=s; if(a<b) while(n--) *a++=*b++; else while(n--) a[n]=b[n]; return d; }
