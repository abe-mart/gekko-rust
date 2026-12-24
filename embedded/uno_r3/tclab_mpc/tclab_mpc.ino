/* Model predictive control of a TCLab on an Arduino Uno R3, without a computer in the loop.
 *
 * controller.h comes from embedded/examples/tclab.py:
 *     python embedded/build_controller.py embedded/examples/tclab.py --board uno_r3 \
 *         -o embedded/uno_r3/tclab_mpc/controller.h
 * How to flash and run it, and what to expect: README.md in this folder.
 *
 * Serial monitor, 115200 baud, line ending "Newline":
 *     g         start (the heaters stay off until then)
 *     s 45 35   set points in degC
 *     x         stop, heaters off
 */
#include <avr/sleep.h>
#include <avr/wdt.h>
#include "controller.h"

/* Wiring and heater scaling of the TCLab shield, as in its own firmware. 100 % is a duty of
 * 200/255 for heater 1 and 100/255 for heater 2; the model's watts per percent assume that. */
const uint8_t SENSOR[2] = {A0, A2};
const uint8_t HEATER[2] = {3, 5};
const uint8_t LED = 9;
const float PWM_PER_PERCENT[2] = {2.0, 1.0};

const uint32_t INTERVAL = 10000; /* ms between cycles: the first time step of the model */
const float TOO_HOT = 75;        /* degC; stops the heaters */
const float SP_MIN = 20, SP_MAX = 65;

static lmpc_t mpc;
static float sp[2] = {50, 40};
static bool running = false;
static uint32_t started, next_cycle, next_check;

static void heat(const float *percent) {
    for (uint8_t i = 0; i < 2; i++) {
        float q = percent ? constrain(percent[i], 0.0f, 100.0f) : 0;
        analogWrite(HEATER[i], (int)(q * PWM_PER_PERCENT[i] + 0.5f));
    }
    analogWrite(LED, percent ? 60 : 4);
}

static void stop(const __FlashStringHelper *why) {
    heat(NULL);
    running = false;
    Serial.print(F("# heaters off: "));
    Serial.println(why);
}

/* TMP36 sensors (10 mV per degC, 500 mV at 0 degC) on a 10-bit converter with a 3.3 V reference.
 * Returns false if a sensor reads what a working one cannot. */
static bool measure(float *t) {
    for (uint8_t i = 0; i < 2; i++) {
        uint16_t sum = 0;
        analogRead(SENSOR[i]); /* let the input settle after switching to it */
        for (uint8_t k = 0; k < 64; k++) sum += analogRead(SENSOR[i]);
        t[i] = sum * (330.0f / 1024 / 64) - 50;
    }
    return t[0] > 0 && t[1] > 0 && t[0] < 125 && t[1] < 125;
}

static void start() {
    float t[2];
    if (!measure(t)) return stop(F("a sensor reading makes no sense"));
    /* States: heater 1, heater 2, sensor 1, sensor 2. The heaters are not measured. */
    const float x[LMPC_NX] = {t[0], t[1], t[0], t[1]}, off[LMPC_NU] = {0, 0};
    lmpc_reset(&mpc, x, off);
    running = true;
    started = next_cycle = millis();
    Serial.println(F("time_s,sp1,sp2,t1,t2,q1,q2,status,solve_ms"));
}

static void print(float v) {
    Serial.print(v);
    Serial.print(',');
}

static void control(const float *t) {
    float u[LMPC_NU];
    uint32_t begin = millis();
    uint8_t status = lmpc_step(&mpc, sp, t, u);
    uint32_t end = millis();
    if (status == LMPC_MODEL_FAILURE || status == LMPC_INVALID_INPUT) {
        return stop(F("the controller found no plan"));
    }
    heat(u);
    print((begin - started) / 1000.0f);
    print(sp[0]);
    print(sp[1]);
    print(t[0]);
    print(t[1]);
    print(u[0]);
    print(u[1]);
    Serial.print(status);
    Serial.print(',');
    Serial.println(end - begin);
}

static void command(char *line) {
    if (line[0] == 'g' && !running) {
        start();
    } else if (line[0] == 'x') {
        stop(F("stopped"));
    } else if (line[0] == 's') {
        char *rest = line + 1, *end;
        float a = strtod(rest, &end), b = end == rest ? NAN : strtod(rest = end, &end);
        if (end != rest && a >= SP_MIN && a <= SP_MAX && b >= SP_MIN && b <= SP_MAX) {
            sp[0] = a;
            sp[1] = b;
        } else {
            Serial.println(F("# two set points from 20 to 65 degC, such as: s 45 35"));
        }
    } else if (line[0] && !(line[0] == 'g' && running)) {
        Serial.println(F("# g: start, x: stop, s 45 35: set points"));
    }
}

static void listen() {
    static char line[20];
    static uint8_t n = 0;
    while (Serial.available()) {
        char ch = Serial.read();
        if (ch == '\n' || ch == '\r') {
            line[n] = 0;
            n = 0;
            command(line);
        } else if (n < sizeof line - 1) {
            line[n++] = ch;
        }
    }
}

void setup() {
    /* If the program ever hangs, the board restarts, and waits here with the heaters off. */
    wdt_enable(WDTO_4S);
    for (uint8_t i = 0; i < 2; i++) pinMode(HEATER[i], OUTPUT);
    pinMode(LED, OUTPUT);
    heat(NULL);
    analogReference(EXTERNAL); /* before any reading: the shield feeds the pin with 3.3 V */
    lmpc_init(&mpc);
    Serial.begin(115200);
    Serial.println(F("# TCLab MPC ready. g: start, x: stop, s 45 35: set points"));
    next_check = millis();
}

void loop() {
    wdt_reset();
    listen();
    uint32_t now = millis();
    bool cycle = running && (int32_t)(now - next_cycle) >= 0;
    if (cycle || (int32_t)(now - next_check) >= 0) {
        next_check = now + 1000;
        float t[2];
        bool sane = measure(t);
        if (running && !sane) {
            stop(F("a sensor reading makes no sense"));
        } else if (running && (t[0] > TOO_HOT || t[1] > TOO_HOT)) {
            stop(F("too hot"));
        } else if (cycle) {
            next_cycle += INTERVAL;
            control(t);
        }
    }
    set_sleep_mode(SLEEP_MODE_IDLE); /* until the next timer tick or character */
    sleep_mode();
}
