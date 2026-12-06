// ESP32 + INMP441 mono microphone -> USB serial, framed stream (protocol "AUD1").
//
// Same audio as before (16 kHz, int32 little-endian holding sign-extended 24-bit PCM),
// but every 256 samples are wrapped in a small frame so the Jetson can:
//   - find frame boundaries without guessing byte alignment (magic word),
//   - reject corrupted data (CRC-16),
//   - see exactly how many samples were lost on the serial link (first_sample counter),
//   - see samples lost inside the ESP32 before reading, e.g. I2S DMA overflow
//     (t_us advances more than n_samples / 16000 s between frames).
//
// Frame layout, little-endian, 1042 bytes for a full frame:
//   offset  size  field
//        0     4  magic         'A','U','D','1'
//        4     4  first_sample  index of the first sample in this frame, counted since boot
//                               (wraps after ~74 h at 16 kHz)
//        8     4  t_us          micros() right after this block was read (wraps after ~71 min)
//       12     2  n_samples     samples in the payload (normally 256)
//       14     2  flags         bit0 = short I2S read, bit1 = first frame after boot
//       16   4*n  payload       n x int32, sign-extended 24-bit PCM (identical to the old stream)
//   16+4*n     2  crc16         CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 0 .. end of payload
//                               (Python: binascii.crc_hqx(frame[:-2], 0xFFFF))
//
// Bandwidth: 62.5 frames/s x 1042 B = 65.1 kB/s, about 71 % of what 921600 baud can carry.

#include <Arduino.h>
#include <ESP_I2S.h>

#define I2S_SCK 26
#define I2S_WS  25
#define I2S_SD  33

#define SAMPLE_RATE   16000
#define BAUD_RATE     921600
#define FRAME_SAMPLES 256                      // 16 ms of audio per frame

static const uint8_t MAGIC[4] = {'A', 'U', 'D', '1'};
static const size_t HEADER_BYTES  = 16;
static const size_t PAYLOAD_BYTES = FRAME_SAMPLES * sizeof(int32_t);

I2SClass I2S;

// Header + payload + CRC in one buffer, 4-byte aligned so the payload can be used as int32_t[].
static uint8_t frame[HEADER_BYTES + PAYLOAD_BYTES + 2] __attribute__((aligned(4)));
static uint32_t sample_index = 0;              // samples read since boot
static bool first_frame = true;

// CRC-16/CCITT-FALSE, bitwise (about 0.5 M iterations/s here, negligible on a 240 MHz core).
static uint16_t crc16_ccitt(const uint8_t *data, size_t len, uint16_t crc = 0xFFFF) {
    while (len--) {
        crc ^= (uint16_t)(*data++) << 8;
        for (int i = 0; i < 8; i++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

void setup() {
    // A larger TX buffer lets Serial.write() return quickly, so the loop gets back to
    // reading I2S before its DMA buffers overflow. Must be set before begin().
    Serial.setTxBufferSize(4096);
    Serial.begin(BAUD_RATE);

    I2S.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);
    if (!I2S.begin(I2S_MODE_STD, SAMPLE_RATE,
                   I2S_DATA_BIT_WIDTH_32BIT,
                   I2S_SLOT_MODE_MONO,
                   I2S_STD_SLOT_LEFT)) {
        // Plain text, so the receiver can show it instead of just "no frames".
        while (true) {
            Serial.println("ERR I2S begin failed");
            delay(1000);
        }
    }
}

void loop() {
    int32_t *pcm = (int32_t *)(frame + HEADER_BYTES);

    size_t bytes_read = I2S.readBytes((char *)pcm, PAYLOAD_BYTES);
    uint32_t t_us = micros();
    uint16_t n = bytes_read / sizeof(int32_t);
    if (n == 0) {
        return;
    }

    // 32-bit I2S slot -> signed 24-bit PCM (arithmetic shift keeps the sign).
    for (uint16_t i = 0; i < n; i++) {
        pcm[i] >>= 8;
    }

    uint16_t flags = (n < FRAME_SAMPLES ? 0x0001 : 0) | (first_frame ? 0x0002 : 0);
    memcpy(frame + 0,  MAGIC, 4);
    memcpy(frame + 4,  &sample_index, 4);
    memcpy(frame + 8,  &t_us, 4);
    memcpy(frame + 12, &n, 2);
    memcpy(frame + 14, &flags, 2);

    size_t len = HEADER_BYTES + (size_t)n * sizeof(int32_t);
    uint16_t crc = crc16_ccitt(frame, len);
    memcpy(frame + len, &crc, 2);

    Serial.write(frame, len + 2);

    sample_index += n;
    first_frame = false;
}
