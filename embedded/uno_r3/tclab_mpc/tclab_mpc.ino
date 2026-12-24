/* Model predictive control of a TCLab on an Arduino Uno R3, without a computer in the loop. Also
 * understands the Python package tclab, as the TCLab's own firmware does.
 *
 * controller.h comes from embedded/examples/tclab.py:
 *     python embedded/build_controller.py embedded/examples/tclab.py --board uno_r3 \
 *         -o embedded/uno_r3/tclab_mpc/controller.h
 * How to flash and run it, and what to expect: README.md in this folder.
 *
 * Serial port, 115200 baud, line ending "Newline". In the serial monitor:
 *     g         start, and write a line per cycle (the heaters stay off until then)
 *     s 45 35   set points in degC
 *     x         stop, heaters off
 * For programs, each command has one line as its answer, and nothing else is written:
 *     T1 T2 R1 R2 VER X, Q1 Q2 P1 P2 LED with a value: as in the TCLab firmware. Q1 and Q2 take
 *               over from the controller. P1 and P2 are the full power of Q1 and Q2 only.
 *     MPC 1     start the controller; MPC 0 stops it. Answer, also to MPC alone: 1 running, 0 off,
 *               or stopped because of -1 a sensor, -2 a high temperature, -3 no plan
 *     SP1 45    set point 1, limited to 20 to 65 degC; SP1 alone reads it. The same for SP2
 */
#include <avr/sleep.h>
#include <avr/wdt.h>
#include "controller.h"

/* Wiring and heater scaling of the TCLab shield, as in its own firmware. 100 % is a duty of
 * 200/255 for heater 1 and 100/255 for heater 2; the model's watts per percent assume that. */
const uint8_t SENSOR[2] = {A0, A2};
const uint8_t HEATER[2] = {3, 5};
const uint8_t LED = 9;
const float FULL_POWER[2] = {200, 100}; /* of 255 */

const uint32_t INTERVAL = 10000; /* ms between cycles: the first time step of the model */
const float TOO_HOT = 75;        /* degC; stops the heaters */
const float SP_MIN = 20, SP_MAX = 65;

static lmpc_t mpc;
static float sp[2] = {50, 40};
static float percent[2], manual_power[2] = {FULL_POWER[0], FULL_POWER[1]};
enum { NO_PLAN = -3, HOT = -2, BAD_SENSOR = -1, OFF = 0, RUNNING = 1 };
static int8_t state = OFF;
static bool logging = false; /* started with g: a person reads along */
static uint32_t started, next_cycle, next_check, led_until;

static void heat(uint8_t i, float value, float power) {
    percent[i] = constrain(value, 0.0f, 100.0f);
    analogWrite(HEATER[i], (int)(percent[i] * power / 100 + 0.5f));
}

static void stop(int8_t why) {
    heat(0, 0, 0);
    heat(1, 0, 0);
    state = why;
    if (!logging) return;
    logging = false;
    Serial.print(F("# heaters off: "));
    Serial.println(why == BAD_SENSOR ? F("a sensor reading makes no sense")
                   : why == HOT      ? F("too hot")
                   : why == NO_PLAN  ? F("the controller found no plan")
                                     : F("stopped"));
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
    if (!measure(t)) return stop(BAD_SENSOR);
    /* States: heater 1, heater 2, sensor 1, sensor 2. The heaters are not measured. */
    const float x[LMPC_NX] = {t[0], t[1], t[0], t[1]}, off[LMPC_NU] = {0, 0};
    lmpc_reset(&mpc, x, off);
    state = RUNNING;
    started = next_cycle = millis();
    if (logging) Serial.println(F("time_s,sp1,sp2,t1,t2,q1,q2,status,solve_ms"));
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
        return stop(NO_PLAN);
    }
    for (uint8_t i = 0; i < 2; i++) heat(i, u[i], FULL_POWER[i]);
    if (!logging) return;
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

/* Commands that end in the number of a heater or sensor, such as "Q1 50". */
static bool numbered(const char *line, const char *rest, bool given, float value) {
    uint8_t i = line[1] - '1';
    float t[2];
    if (line[0] == 'S' && line[1] == 'P') {
        i = line[2] - '1';
        if (i > 1) return false;
        if (given) sp[i] = constrain(value, SP_MIN, SP_MAX);
        Serial.println(sp[i]);
        return true;
    }
    if (i > 1 || (*rest && !given)) return false;
    if (line[0] == 'T') {
        measure(t);
        Serial.println(t[i]);
    } else if (line[0] == 'R' || (line[0] == 'Q' && !given)) {
        Serial.println(percent[i]);
    } else if (line[0] == 'Q') {
        logging = false;
        if (state == RUNNING) stop(OFF);
        heat(i, value, manual_power[i]);
        Serial.println(percent[i]);
    } else if (line[0] == 'P') {
        if (given) manual_power[i] = constrain(value, 0.0f, 255.0f);
        Serial.println(manual_power[i]);
    } else {
        return false;
    }
    return true;
}

static void command(char *line) {
    if (!line[0]) return;
    const char *rest = strchr(line, ' ');
    if (!rest) rest = line + strlen(line);
    char *end, *end2;
    float a = strtod(rest, &end), b = strtod(end, &end2);
    bool given = end != rest && !isnan(a);

    if (!strcmp_P(line, PSTR("g"))) {
        if (state == RUNNING && logging) return;
        logging = true;
        start();
    } else if (!strcmp_P(line, PSTR("x"))) {
        logging = true;
        stop(OFF);
    } else if (!strcmp_P(line, PSTR("X"))) {
        logging = false;
        stop(OFF);
        Serial.println(F("Stop"));
    } else if (line[0] == 's' && given && end2 != end && a >= SP_MIN && a <= SP_MAX &&
               b >= SP_MIN && b <= SP_MAX) {
        sp[0] = a;
        sp[1] = b;
        if (!logging) Serial.println(F("# ok"));
    } else if (!strcmp_P(line, PSTR("VER"))) {
        Serial.println(F("TCLab MPC firmware 1.0"));
    } else if (!strncmp_P(line, PSTR("LED"), 3) && given) {
        a = constrain(a, 0.0f, 100.0f);
        led_until = millis() + 10000;
        analogWrite(LED, (int)(a * 2.55f));
        Serial.println(a);
    } else if (!strncmp_P(line, PSTR("MPC"), 3)) {
        if (given) {
            logging = false;
            if (a == 0) stop(OFF);
            else if (state != RUNNING) start();
        }
        Serial.println(state);
    } else if (!numbered(line, rest, given, a)) {
        Serial.println(F("# g: start, x: stop, s 45 35: set points from 20 to 65 degC"));
    }
}

static void listen() {
    static char line[24];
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
    stop(OFF);
    analogReference(EXTERNAL); /* before any reading: the shield feeds the pin with 3.3 V */
    lmpc_init(&mpc);
    Serial.begin(115200);
    /* No greeting: tclab would take it for the answer to its first command. */
    next_check = millis();
}

void loop() {
    wdt_reset();
    listen();
    uint32_t now = millis();
    bool cycle = state == RUNNING && (int32_t)(now - next_cycle) >= 0;
    if (cycle || (int32_t)(now - next_check) >= 0) {
        next_check = now + 1000;
        float t[2];
        bool sane = measure(t), heating = state == RUNNING || percent[0] > 0 || percent[1] > 0;
        if (heating && !sane) {
            stop(BAD_SENSOR);
        } else if (heating && (t[0] > TOO_HOT || t[1] > TOO_HOT)) {
            stop(HOT);
        } else if (cycle) {
            next_cycle += INTERVAL;
            control(t);
        }
        if ((int32_t)(now - led_until) >= 0) {
            led_until = now;
            analogWrite(LED, percent[0] > 0 || percent[1] > 0 ? 60 : 4);
        }
    }
    set_sleep_mode(SLEEP_MODE_IDLE); /* until the next timer tick or character */
    sleep_mode();
}
