#include <cstdio>
#include "ap_fixed.h"
#include "hls_stream.h"
#include "hls_vector.h"



// ------------- log color -------------
#define ANSI_FG_BLACK "\33[1;30m"
#define ANSI_FG_RED "\33[1;31m"
#define ANSI_FG_GREEN "\33[1;32m"
#define ANSI_FG_YELLOW "\33[1;33m"
#define ANSI_FG_BLUE "\33[1;34m"
#define ANSI_FG_MAGENTA "\33[1;35m"
#define ANSI_FG_CYAN "\33[1;36m"
#define ANSI_FG_WHITE "\33[1;37m"
#define ANSI_BG_BLACK "\33[1;40m"
#define ANSI_BG_RED "\33[1;41m"
#define ANSI_BG_GREEN "\33[1;42m"
#define ANSI_BG_YELLOW "\33[1;43m"
#define ANSI_BG_BLUE "\33[1;44m"
#define ANSI_BG_MAGENTA "\33[1;35m"
#define ANSI_BG_CYAN "\33[1;46m"
#define ANSI_BG_WHITE "\33[1;47m"
#define ANSI_NONE "\33[0m"

#define _Log(...)            \
    do                       \
    {                        \
        printf(__VA_ARGS__); \
    } while (0)

#define ANSI_FMT(str, fmt) fmt str ANSI_NONE

#define Log(format, ...)                                               \
    _Log(ANSI_FMT("[%s:%d %s] " format, ANSI_FG_GREEN) "\n", __FILE__, \
         __LINE__, __func__, ##__VA_ARGS__)

int main(int argc, const char *argv[])
{
   ap_fixed<16, 2> a = 0.123;
   int b=4;
   int c=244;
   int result=a*b*c;
   Log("result=%d",result);

   Log("done");
   return 0;
}
// int main(int argc, const char* argv[]) {
//     hls::vector<int16_t, 192> in;
//     hls::vector<int8_t, 192> out;
//
//     float in_scale_factor;
//     float out_scale_factor;
//
//     hls::stream<hls::vector<int16_t, 192>> stm_in;
//     hls::stream<hls::vector<int8_t, 192>> stm_out;
//
//     for (uint8_t i = 0; i < 197; i++) {
//         for (uint8_t j = 0; j < 192; j++) {
//             in[j] = x_1[i][j];
//         }
//         stm_in.write(in);
//     }
//
//     vit_block(stm_in, stm_out, in_scale_factor, &in_scale_factor);
//
//     for (uint8_t i = 0; i < 197; i++) {
//         out = stm_out.read();
//
//         for (uint8_t j = 0; j < 192; j++) {
//             // Log("%d", out[j]);
//         }
//     }
//
//     return 0;
// }
