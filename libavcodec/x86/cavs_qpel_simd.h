/*
 * AVS QPEL template, instantiated with SSE2 and AVX2 32-bit vectors.
 * This file is part of FFmpeg and is licensed under the LGPL v2.1 or later.
 */

#define JOIN3_(a,b,c) a##b##c
#define JOIN3(a,b,c) JOIN3_(a,b,c)
#define FN(a) JOIN3(a,_,SUFFIX)

static TARGET av_always_inline V FN(filter)(V a, V b, V c, V d, V e, V f, int phase)
{
    if (phase == 2) {
        V s = ADD(c,d);
        return SUB(ADD(SHL(s,2),s), ADD(b,e));
    } else {
        V middle = phase == 1 ? c : d;
        V next = phase == 1 ? d : c;
        V near = phase == 1 ? e : b;
        V far = phase == 1 ? b : e;
        V outer = phase == 1 ? a : f;
        V p96 = ADD(SHL(middle,6), SHL(middle,5));
        V p42 = ADD(ADD(SHL(next,5), SHL(next,3)), SHL(next,1));
        V n7 = SUB(SHL(near,3), near);
        return SUB(SUB(ADD(p96,p42), n7), ADD(SHL(far,1),outer));
    }
}

static TARGET av_always_inline V FN(horizontal)(const uint8_t *s, int phase)
{
    return FN(filter)(LOAD(s-2), LOAD(s-1), LOAD(s), LOAD(s+1), LOAD(s+2), LOAD(s+3), phase);
}

static TARGET av_always_inline void FN(qpel)(uint8_t *dst, const uint8_t *src,
                                             ptrdiff_t stride, int n, int xphase,
                                             int yphase, int avg)
{
    for (int x = 0; x < n; x += LANES) {
        if (!yphase) {
            for (int y = 0; y < n; y++) {
                V a = FN(horizontal)(src+y*stride+x, xphase);
                if (xphase == 2)
                    a = SAR(ADD(a,SET(4)),3);
                else
                    a = SAR(ADD(a,SET(64)),7);
                STORE(dst+y*stride+x,a,avg);
            }
        } else if (!xphase) {
            for (int y = 0; y < n; y++) {
                const uint8_t *s = src+y*stride+x;
                V a = FN(filter)(LOAD(s-2*stride),LOAD(s-stride),LOAD(s),
                                  LOAD(s+stride),LOAD(s+2*stride),LOAD(s+3*stride),yphase);
                if (yphase == 2)
                    a = SAR(ADD(a,SET(4)),3);
                else
                    a = SAR(ADD(a,SET(64)),7);
                STORE(dst+y*stride+x,a,avg);
            }
        } else {
            V tmp[16+5];
            const int odd = (xphase & 1) && (yphase & 1);
            const int hp = odd ? 2 : xphase;
            const int vp = odd ? 2 : yphase;
            for (int y = 0; y < n+5; y++)
                tmp[y] = FN(horizontal)(src+(y-2)*stride+x,hp);
            for (int y = 0; y < n; y++) {
                V a = FN(filter)(tmp[y],tmp[y+1],tmp[y+2],tmp[y+3],tmp[y+4],tmp[y+5],vp);
                if (odd) {
                    V original = LOAD(src+(y+(yphase==3))*stride+x+(xphase==3));
                    a = SAR(ADD(ADD(a,SHL(original,6)),SET(64)),7);
                } else if (xphase == 2 && yphase == 2) {
                    a = SAR(ADD(a,SET(32)),6);
                } else {
                    a = SAR(ADD(a,SET(512)),10);
                }
                STORE(dst+y*stride+x,a,avg);
            }
        }
    }
}

#define WRAP(OP,N,X,Y,A) \
static TARGET void JOIN3(OP##N##_mc##X##Y,_,SUFFIX)(uint8_t *d, const uint8_t *s, ptrdiff_t stride) \
{ FN(qpel)(d,s,stride,N,X,Y,A); }
#define PHASES(OP,N,A) \
    WRAP(OP,N,1,0,A) WRAP(OP,N,2,0,A) WRAP(OP,N,3,0,A) \
    WRAP(OP,N,0,1,A) WRAP(OP,N,1,1,A) WRAP(OP,N,2,1,A) WRAP(OP,N,3,1,A) \
    WRAP(OP,N,0,2,A) WRAP(OP,N,1,2,A) WRAP(OP,N,2,2,A) WRAP(OP,N,3,2,A) \
    WRAP(OP,N,0,3,A) WRAP(OP,N,1,3,A) WRAP(OP,N,2,3,A) WRAP(OP,N,3,3,A)
PHASES(put,8,0)
PHASES(put,16,0)
PHASES(avg,8,1)
PHASES(avg,16,1)

#define ENTRY(OP,N,X,Y) JOIN3(OP##N##_mc##X##Y,_,SUFFIX)
#define ROW(OP,N) { NULL, ENTRY(OP,N,1,0),ENTRY(OP,N,2,0),ENTRY(OP,N,3,0), \
    ENTRY(OP,N,0,1),ENTRY(OP,N,1,1),ENTRY(OP,N,2,1),ENTRY(OP,N,3,1), \
    ENTRY(OP,N,0,2),ENTRY(OP,N,1,2),ENTRY(OP,N,2,2),ENTRY(OP,N,3,2), \
    ENTRY(OP,N,0,3),ENTRY(OP,N,1,3),ENTRY(OP,N,2,3),ENTRY(OP,N,3,3) }
static const qpel_mc_func FN(put_qpel)[2][16] = { ROW(put,16), ROW(put,8) };
static const qpel_mc_func FN(avg_qpel)[2][16] = { ROW(avg,16), ROW(avg,8) };

#undef ROW
#undef ENTRY
#undef PHASES
#undef WRAP
#undef FN
#undef JOIN3
#undef JOIN3_
#undef V
#undef LANES
#undef SUFFIX
#undef TARGET
#undef Z
#undef SET
#undef ADD
#undef SUB
#undef SHL
#undef SAR
#undef LOAD
#undef STORE
