#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "driver/uart.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_rom_crc.h"

#include "pslg_int8_fashion_esp32.h"

// =============================================================================
// CONFIGURAÇÃO DA UART1 (FTDI)
// =============================================================================
#define FTDI_UART_NUM   UART_NUM_1
#define FTDI_TX_PIN     17
#define FTDI_RX_PIN     18
#define FTDI_BAUD_RATE  460800

// =============================================================================
// 1. WORKSPACE ESTÁTICO EM SRAM INTERNA (ZERO MALLOC / ZERO PSRAM)
// =============================================================================
static float   g_lut_sin[PSLG_NUM_FREQS][PSLG_RES];
static float   g_lut_cos[PSLG_NUM_FREQS][PSLG_RES];

static float   g_w[PSLG_W_DIM];
static float   g_s1_style[PSLG_H_DIM];
static int32_t g_s2_style[PSLG_H_DIM];
static int32_t g_s3_style[PSLG_H_DIM];

typedef struct {
    float  h1[PSLG_H_DIM];
    float  h2[PSLG_H_DIM];
    float  h3[PSLG_H_DIM];
    int8_t q[PSLG_H_DIM];
} core_scratch_t;

static core_scratch_t g_scratch[2];
static uint8_t        g_img_u8[PSLG_RES * PSLG_RES];

static SemaphoreHandle_t g_sem_start = NULL;
static SemaphoreHandle_t g_sem_done  = NULL;

// =============================================================================
// 2. KERNELS INT8 E ENGINE DUAL-CORE
// =============================================================================
static inline int8_t quantize_i8(float x, float inv_scale) {
    int32_t q = (int32_t)lrintf(x * inv_scale);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return (int8_t)q;
}

static void init_fourier_lut(void) {
    const float pi = 3.14159265358979323846f;
    for (int k = 0; k < PSLG_NUM_FREQS; ++k) {
        float freq = (float)(1 << k) * pi;
        for (int i = 0; i < PSLG_RES; ++i) {
            float c = -1.0f + (2.0f * (float)i) / (float)(PSLG_RES - 1);
            g_lut_sin[k][i] = sinf(c * freq);
            g_lut_cos[k][i] = cosf(c * freq);
        }
    }
}

static void pslg_run_stage1(const float z[PSLG_Z_DIM]) {
    float lem_h[PSLG_LEM_H];

    for (int o = 0; o < PSLG_LEM_H; ++o) {
        const float *row = &LEM_W0[o * PSLG_Z_DIM];
        float sum = LEM_B0[o];
        for (int i = 0; i < PSLG_Z_DIM; i += 4) {
            sum += row[i] * z[i] + row[i + 1] * z[i + 1]
                 + row[i + 2] * z[i + 2] + row[i + 3] * z[i + 3];
        }
        lem_h[o] = (sum >= 0.0f) ? sum : (0.2f * sum);
    }

    for (int o = 0; o < PSLG_W_DIM; ++o) {
        const float *row = &LEM_W1[o * PSLG_LEM_H];
        float sum = LEM_B1[o];
        for (int i = 0; i < PSLG_LEM_H; i += 4) {
            sum += row[i] * lem_h[i] + row[i + 1] * lem_h[i + 1]
                 + row[i + 2] * lem_h[i + 2] + row[i + 3] * lem_h[i + 3];
        }
        g_w[o] = tanhf(sum);
    }

    for (int o = 0; o < PSLG_H_DIM; ++o) {
        const float *ww = &L1_W_W[o * PSLG_W_DIM];
        float sum = L1_B[o];
        for (int k = 0; k < PSLG_W_DIM; k += 4) {
            sum += ww[k] * g_w[k] + ww[k + 1] * g_w[k + 1]
                 + ww[k + 2] * g_w[k + 2] + ww[k + 3] * g_w[k + 3];
        }
        g_s1_style[o] = sum;
    }

    int8_t w_q2[PSLG_W_DIM];
    int8_t w_q3[PSLG_W_DIM];
    for (int k = 0; k < PSLG_W_DIM; ++k) {
        w_q2[k] = quantize_i8(g_w[k], L2_INV_ACT_SCALE);
        w_q3[k] = quantize_i8(g_w[k], L3_INV_ACT_SCALE);
    }

    for (int o = 0; o < PSLG_H_DIM; ++o) {
        const int8_t *ww2 = &L2_W_W[o * PSLG_W_DIM];
        const int8_t *ww3 = &L3_W_W[o * PSLG_W_DIM];
        int32_t acc2 = 0, acc3 = 0;
        for (int k = 0; k < PSLG_W_DIM; k += 4) {
            acc2 += (int32_t)ww2[k]     * (int32_t)w_q2[k]
                  + (int32_t)ww2[k + 1] * (int32_t)w_q2[k + 1]
                  + (int32_t)ww2[k + 2] * (int32_t)w_q2[k + 2]
                  + (int32_t)ww2[k + 3] * (int32_t)w_q2[k + 3];
            acc3 += (int32_t)ww3[k]     * (int32_t)w_q3[k]
                  + (int32_t)ww3[k + 1] * (int32_t)w_q3[k + 1]
                  + (int32_t)ww3[k + 2] * (int32_t)w_q3[k + 2]
                  + (int32_t)ww3[k + 3] * (int32_t)w_q3[k + 3];
        }
        g_s2_style[o] = acc2;
        g_s3_style[o] = acc3;
    }
}

static void pslg_render_rows(int row_start, int row_end, core_scratch_t *sc) {
    float f_vec[PSLG_FOURIER_DIM];

    for (int py = row_start; py < row_end; ++py) {
        for (int k = 0; k < PSLG_NUM_FREQS; ++k) {
            f_vec[4 * k + 2] = g_lut_sin[k][py];
            f_vec[4 * k + 3] = g_lut_cos[k][py];
        }

        for (int px = 0; px < PSLG_RES; ++px) {
            for (int k = 0; k < PSLG_NUM_FREQS; ++k) {
                f_vec[4 * k + 0] = g_lut_sin[k][px];
                f_vec[4 * k + 1] = g_lut_cos[k][px];
            }

            for (int o = 0; o < PSLG_H_DIM; ++o) {
                const float *wf = &L1_W_F[o * PSLG_FOURIER_DIM];
                float sum = g_s1_style[o];
                for (int k = 0; k < PSLG_FOURIER_DIM; k += 4) {
                    sum += wf[k]     * f_vec[k]
                         + wf[k + 1] * f_vec[k + 1]
                         + wf[k + 2] * f_vec[k + 2]
                         + wf[k + 3] * f_vec[k + 3];
                }
                sc->h1[o] = (sum >= 0.0f) ? sum : (0.2f * sum);
            }

            for (int k = 0; k < PSLG_H_DIM; ++k) {
                sc->q[k] = quantize_i8(sc->h1[k], L2_INV_ACT_SCALE);
            }
            for (int o = 0; o < PSLG_H_DIM; ++o) {
                const int8_t *wh = &L2_W_H[o * PSLG_H_DIM];
                int32_t acc = g_s2_style[o];
                for (int k = 0; k < PSLG_H_DIM; k += 8) {
                    acc += (int32_t)wh[k]     * (int32_t)sc->q[k]
                         + (int32_t)wh[k + 1] * (int32_t)sc->q[k + 1]
                         + (int32_t)wh[k + 2] * (int32_t)sc->q[k + 2]
                         + (int32_t)wh[k + 3] * (int32_t)sc->q[k + 3]
                         + (int32_t)wh[k + 4] * (int32_t)sc->q[k + 4]
                         + (int32_t)wh[k + 5] * (int32_t)sc->q[k + 5]
                         + (int32_t)wh[k + 6] * (int32_t)sc->q[k + 6]
                         + (int32_t)wh[k + 7] * (int32_t)sc->q[k + 7];
                }
                float v = ((float)acc * L2_COMB_SCALE[o] + L2_BN_OFFSET[o] + sc->h1[o]) * 0.70710678f;
                sc->h2[o] = (v >= 0.0f) ? v : (0.2f * v);
            }

            for (int k = 0; k < PSLG_H_DIM; ++k) {
                sc->q[k] = quantize_i8(sc->h2[k], L3_INV_ACT_SCALE);
            }
            for (int o = 0; o < PSLG_H_DIM; ++o) {
                const int8_t *wh = &L3_W_H[o * PSLG_H_DIM];
                int32_t acc = g_s3_style[o];
                for (int k = 0; k < PSLG_H_DIM; k += 8) {
                    acc += (int32_t)wh[k]     * (int32_t)sc->q[k]
                         + (int32_t)wh[k + 1] * (int32_t)sc->q[k + 1]
                         + (int32_t)wh[k + 2] * (int32_t)sc->q[k + 2]
                         + (int32_t)wh[k + 3] * (int32_t)sc->q[k + 3]
                         + (int32_t)wh[k + 4] * (int32_t)sc->q[k + 4]
                         + (int32_t)wh[k + 5] * (int32_t)sc->q[k + 5]
                         + (int32_t)wh[k + 6] * (int32_t)sc->q[k + 6]
                         + (int32_t)wh[k + 7] * (int32_t)sc->q[k + 7];
                }
                float v = ((float)acc * L3_COMB_SCALE[o] + L3_BN_OFFSET[o] + sc->h2[o]) * 0.70710678f;
                sc->h3[o] = (v >= 0.0f) ? v : (0.2f * v);
            }

            float out_sum = OUT_B;
            for (int k = 0; k < PSLG_H_DIM; k += 4) {
                out_sum += (float)quantize_i8(sc->h3[k],     OUT_INV_ACT_SCALE) * OUT_W_SCALED[k]
                         + (float)quantize_i8(sc->h3[k + 1], OUT_INV_ACT_SCALE) * OUT_W_SCALED[k + 1]
                         + (float)quantize_i8(sc->h3[k + 2], OUT_INV_ACT_SCALE) * OUT_W_SCALED[k + 2]
                         + (float)quantize_i8(sc->h3[k + 3], OUT_INV_ACT_SCALE) * OUT_W_SCALED[k + 3];
            }
            float px_f = tanhf(out_sum);
            if (px_f > 1.0f) px_f = 1.0f;
            else if (px_f < -1.0f) px_f = -1.0f;

            int px_u8 = (int)lrintf((px_f + 1.0f) * 127.5f);
            if (px_u8 < 0) px_u8 = 0;
            else if (px_u8 > 255) px_u8 = 255;
            g_img_u8[py * PSLG_RES + px] = (uint8_t)px_u8;
        }
    }
}

static void core1_worker_task(void *arg) {
    (void)arg;
    for (;;) {
        xSemaphoreTake(g_sem_start, portMAX_DELAY);
        pslg_render_rows(PSLG_RES / 2, PSLG_RES, &g_scratch[1]);
        xSemaphoreGive(g_sem_done);
    }
}

static void pslg_generate_frame(const float z[PSLG_Z_DIM], uint32_t *s1_us, uint32_t *s2_us) {
    int64_t t0 = esp_timer_get_time();
    pslg_run_stage1(z);
    int64_t t1 = esp_timer_get_time();

    xSemaphoreGive(g_sem_start);
    pslg_render_rows(0, PSLG_RES / 2, &g_scratch[0]);
    xSemaphoreTake(g_sem_done, portMAX_DELAY);
    int64_t t2 = esp_timer_get_time();

    if (s1_us) *s1_us = (uint32_t)(t1 - t0);
    if (s2_us) *s2_us = (uint32_t)(t2 - t1);
}

static void sample_random_z(float z[PSLG_Z_DIM]) {
    const float two_pi = 6.28318530717958647692f;
    for (int i = 0; i < PSLG_Z_DIM; i += 2) {
        float u1 = ((float)(esp_random() & 0xFFFFFF) + 1.0f) / 16777217.0f;
        float u2 = ((float)(esp_random() & 0xFFFFFF) + 1.0f) / 16777217.0f;
        float r  = sqrtf(-2.0f * logf(u1));
        z[i]     = r * cosf(two_pi * u2);
        z[i + 1] = r * sinf(two_pi * u2);
    }
}

// =============================================================================
// 3. TRANSPORTE BINÁRIO VIA FTDI (UART1): [PSLG][id][s1_us][s2_us][1024 B][CRC32]
// =============================================================================
static void init_ftdi_uart(void) {
    const uart_config_t cfg = {
        .baud_rate  = FTDI_BAUD_RATE,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(FTDI_UART_NUM, 256, 2048, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(FTDI_UART_NUM, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(FTDI_UART_NUM, FTDI_TX_PIN, FTDI_RX_PIN,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
}

static void send_frame_ftdi(uint32_t frame_id, uint32_t s1_us, uint32_t s2_us) {
    uint8_t hdr[16];
    hdr[0] = 'P'; hdr[1] = 'S'; hdr[2] = 'L'; hdr[3] = 'G';
    memcpy(&hdr[4],  &frame_id, 4);
    memcpy(&hdr[8],  &s1_us,    4);
    memcpy(&hdr[12], &s2_us,    4);

    uint32_t crc = esp_rom_crc32_le(0, g_img_u8, sizeof(g_img_u8));

    uart_write_bytes(FTDI_UART_NUM, (const char *)hdr, sizeof(hdr));
    uart_write_bytes(FTDI_UART_NUM, (const char *)g_img_u8, sizeof(g_img_u8));
    uart_write_bytes(FTDI_UART_NUM, (const char *)&crc, sizeof(crc));
    uart_wait_tx_done(FTDI_UART_NUM, pdMS_TO_TICKS(500));
}

// =============================================================================
// 4. AUTO-TESTE NO BOOT + SERVIDOR IMAGEM-POR-IMAGEM NO FTDI
// =============================================================================
void app_main(void) {
    init_fourier_lut();
    init_ftdi_uart();

    g_sem_start = xSemaphoreCreateBinary();
    g_sem_done  = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(core1_worker_task, "pslg_c1", 4096, NULL, 5, NULL, 1);

    // Auto-teste rápido no boot (logado na USB nativa)
    uint32_t s1_us = 0, s2_us = 0;
    pslg_generate_frame(TEST_Z[0], &s1_us, &s2_us);
    int32_t sum_abs = 0, max_err = 0;
    for (int i = 0; i < PSLG_RES * PSLG_RES; ++i) {
        int32_t d = abs((int32_t)g_img_u8[i] - (int32_t)TEST_REF_U8[0][i]);
        sum_abs += d;
        if (d > max_err) max_err = d;
    }

    printf("\n====================================================================\n");
    printf("   ESP32-S3 PSLG-INT8 (Fashion-MNIST) — FTDI IMAGE SERVER READY     \n");
    printf("====================================================================\n");
    printf(" -> Self-Test #0 : MAE=%.4f LSB | Max=%ld LSB | S1=%.2f ms | S2=%.2f ms\n",
           (float)sum_abs / 1024.0f, (long)max_err, s1_us / 1000.0f, s2_us / 1000.0f);
    printf(" -> FTDI UART1   : TX=GPIO%d | RX=GPIO%d | Baud=%d\n",
           FTDI_TX_PIN, FTDI_RX_PIN, FTDI_BAUD_RATE);
    printf(" -> Free SRAM    : %u B | PSRAM used: 0 B\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf(" -> Aguardando comandos no FTDI ('G'=nova imagem, '0'..'2'=golden)...\n");
    printf("====================================================================\n");

    uint32_t frame_id = 0;
    float z_buf[PSLG_Z_DIM];
    uint8_t cmd = 0;

    for (;;) {
        int len = uart_read_bytes(FTDI_UART_NUM, &cmd, 1, pdMS_TO_TICKS(100));
        if (len <= 0) continue;

        const float *z_ptr = NULL;
        const char  *tag   = "RAND";

        if (cmd == 'G' || cmd == 'g') {
            sample_random_z(z_buf);
            z_ptr = z_buf;
        } else if (cmd >= '0' && cmd < ('0' + PSLG_TEST_N)) {
            int idx = cmd - '0';
            z_ptr = TEST_Z[idx];
            tag   = "GOLD";
        } else {
            continue;
        }

        frame_id++;
        pslg_generate_frame(z_ptr, &s1_us, &s2_us);
        send_frame_ftdi(frame_id, s1_us, s2_us);

        float total_ms = (s1_us + s2_us) / 1000.0f;
        printf("[FTDI TX] Frame #%04lu (%s) | Stage1=%.2f ms | Stage2=%.2f ms | Total=%.2f ms (%.2f FPS)\n",
               (unsigned long)frame_id, tag, s1_us / 1000.0f, s2_us / 1000.0f, total_ms, 1000.0f / total_ms);
    }
}