/* A controller behind the line protocol of embedded/src/lib.rs, for the PC (standard input
 * and output) and for an ATmega328P (serial port), so that build_controller.Board can drive both.
 * Numbers are floats written as 8 hex digits of their bits. */
#include "controller.h"

static lmpc_t mpc;

#ifdef __AVR__
#include <avr/interrupt.h>
#include <avr/io.h>

static volatile uint16_t overflows;
ISR(TIMER1_OVF_vect) { overflows++; }

/* CPU cycles since the timer was started. */
static uint32_t cycles(void) {
    uint8_t s = SREG;
    cli();
    uint16_t low = TCNT1, high = overflows;
    if ((TIFR1 & _BV(TOV1)) && low < 0x8000) high++;
    SREG = s;
    return ((uint32_t)high << 16) | low;
}

static void put(char ch) {
    while (!(UCSR0A & _BV(UDRE0))) {}
    UDR0 = ch;
}
static char get(void) {
    while (!(UCSR0A & _BV(RXC0))) {}
    return UDR0;
}

/* Paint the unused RAM before main, to find the deepest stack use later. */
extern uint8_t _end;
void paint(void) __attribute__((naked, used, section(".init3")));
void paint(void) {
    uint8_t *p = &_end;
    while (p < (uint8_t *)SP) *p++ = 0xA5;
}
static uint16_t untouched(void) {
    uint16_t n = 0;
    for (const uint8_t *p = &_end; *p == 0xA5; p++) n++;
    return n;
}

static void setup(void) {
    UCSR0A = _BV(U2X0);
    UBRR0 = 1; /* 1 Mbaud at 16 MHz */
    UCSR0B = _BV(RXEN0) | _BV(TXEN0);
    TCCR1B = _BV(CS10);
    TIMSK1 = _BV(TOIE1);
    sei();
}
#else
#include <stdio.h>
#include <stdlib.h>
static uint32_t cycles(void) { return 0; }
static void put(char ch) {
    putchar(ch);
    if (ch == '\n') fflush(stdout);
}
static char get(void) {
    int ch = getchar();
    if (ch == EOF) exit(0);
    return (char)ch;
}
static void setup(void) {}
#endif

static void put_number(uint32_t v) {
    char s[10];
    uint8_t n = 0;
    do s[n++] = '0' + v % 10;
    while (v /= 10);
    while (n) put(s[--n]);
}
static void put_float(float f) {
    uint32_t v;
    memcpy(&v, &f, 4);
    for (int8_t i = 28; i >= 0; i -= 4) put("0123456789abcdef"[(v >> i) & 15]);
    put(' ');
}
/* " xxxxxxxx" per number */
static void get_floats(float *f, uint8_t n) {
    for (uint8_t i = 0; i < n; i++) {
        uint32_t v = 0;
        get();
        for (uint8_t k = 0; k < 8; k++) {
            char ch = get();
            v = (v << 4) | (uint8_t)(ch <= '9' ? ch - '0' : ch - 'a' + 10);
        }
        memcpy(&f[i], &v, 4);
    }
}
static void put_text(const char *s) {
    while (*s) put(*s++);
}

/* Not inlined: their arrays must not add to the stack below the solver. */
static void __attribute__((noinline)) request_reset(void) {
    float x[LMPC_NX], u[LMPC_NU];
    get_floats(x, LMPC_NX);
    get_floats(u, LMPC_NU);
    lmpc_reset(&mpc, x, u);
    put_text("ok");
}
static void __attribute__((noinline)) request_solve(char what) {
    float sp[LMPC_NY + 1], y[LMPC_NY + 1], u[LMPC_NU];
    get_floats(sp, LMPC_NY);
    if (what == 'S') get_floats(y, LMPC_NY);
    uint32_t start = cycles();
    uint8_t status = what == 'S' ? lmpc_step(&mpc, sp, y, u) : lmpc_solve(&mpc, sp, u, 20);
    uint32_t cost = cycles() - start;
    for (uint8_t j = 0; j < LMPC_NU; j++) put_float(u[j]);
    put_number(status);
    put(' ');
    put_number(mpc.sweeps);
    put(' ');
    put_float(NAN); /* the objective is not computed */
#if LMPC_NONLINEAR
    put_float(mpc.change);
#else
    put_float(0);
#endif
    put_float(mpc.violation);
    put_number(cost);
}

int main(void) {
    setup();
    lmpc_init(&mpc);
    for (;;) {
        char what = get();
        if (what == 'R') {
            request_reset();
        } else if (what == 'T') {
            get_floats(mpc.x, LMPC_NX);
            put_text("ok");
        } else if (what == 'S' || what == 'O') {
            request_solve(what);
#if LMPC_NP
        } else if (what == 'U') {
            for (uint8_t i = 0; i < LMPC_NP; i++) put_float(mpc.p[i]);
#endif
        } else if (what == 'L') {
#if LMPC_NONLINEAR
            for (uint8_t i = 0; i < LMPC_NZ; i++) put_float(mpc.z[i]);
#else
            for (uint8_t i = 0; i < LMPC_NU; i++) put_float(lmpc_input(&mpc, i));
#endif
        } else if (what == 'X') {
            for (uint8_t i = 0; i < LMPC_NX; i++) put_float(mpc.x[i]);
        } else if (what == 'M') {
            put_number(sizeof mpc);
            put(' ');
#ifdef __AVR__
            uint16_t space = RAMEND + 1 - (uint16_t)&_end;
            put_number(space - untouched());
            put(' ');
            put_number(space);
#else
            put_text("0 0");
#endif
        } else {
            put_text("error");
        }
        while (get() != '\n') {}
        put('\n');
    }
}
