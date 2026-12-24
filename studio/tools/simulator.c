/* An Arduino Uno R3 on simavr, for any generated sketch. Usage: simulator program.elf aref_mV
 *
 * Each input line is `ms mV0 .. mV5 text`: run that long with these voltages on A0 to A5, after typing
 * the text (may be empty) and a newline. The answer is what the program wrote, then a line
 * `= d3 d5 d6 d9 d10 d11 sp`: mean duty of the PWM pins and the lowest stack pointer so far.
 * Derived from embedded/uno_r3/sketch_simulator.c. */
#include <simavr/avr_adc.h>
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>
#include <simavr/sim_irq.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { SPL = 0x5d, PORTB = 0x25, PORTD = 0x2b };
/* Data addresses: port and its bit, the timer's control register and enable bit, compare register. */
static const struct { int port, bit, control, enable, compare; } PWM[6] = {
    {PORTD, 3, 0xb0, 0x20, 0xb4}, {PORTD, 5, 0x44, 0x20, 0x48}, {PORTD, 6, 0x44, 0x80, 0x47},
    {PORTB, 1, 0x80, 0x80, 0x88}, {PORTB, 2, 0x80, 0x20, 0x8a}, {PORTB, 3, 0xb0, 0x80, 0xb3}};

static int ready = 1;
static void on_output(struct avr_irq_t *irq, uint32_t value, void *param) {
    if (value != '\r') putchar((int)value);
}
static void on_ready(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 1; }
static void on_full(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 0; }
static void on_sleep(avr_t *avr, avr_cycle_count_t cycles) {} /* simavr would wait in real time */

int main(int argc, char **argv) {
    elf_firmware_t firmware;
    memset(&firmware, 0, sizeof firmware);
    int out = dup(STDOUT_FILENO); /* the loader writes to standard output */
    dup2(STDERR_FILENO, STDOUT_FILENO);
    if (argc != 3 || elf_read_firmware(argv[1], &firmware)) return 1;
    avr_t *avr = avr_make_mcu_by_name("atmega328p");
    if (!avr) return 1;
    avr_init(avr);
    avr->log = LOG_ERROR;
    avr->sleep = on_sleep;
    avr_load_firmware(avr, &firmware);
    avr->frequency = 16000000;
    avr->vcc = avr->avcc = 5000;
    avr->aref = atoi(argv[2]);
    fflush(stdout);
    dup2(out, STDOUT_FILENO);

    uint32_t flags = 0;
    avr_ioctl(avr, AVR_IOCTL_UART_GET_FLAGS('0'), &flags);
    flags &= ~(AVR_UART_FLAG_STDIO | AVR_UART_FLAG_POLL_SLEEP);
    avr_ioctl(avr, AVR_IOCTL_UART_SET_FLAGS('0'), &flags);
    avr_irq_t *in = avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_INPUT);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_OUTPUT),
                            on_output, NULL);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_OUT_XON),
                            on_ready, NULL);
    avr_irq_register_notify(avr_io_getirq(avr, AVR_IOCTL_UART_GETIRQ('0'), UART_IRQ_OUT_XOFF),
                            on_full, NULL);

    char line[300];
    unsigned lowest = 0xffff;
    while (fgets(line, sizeof line, stdin)) {
        char *text;
        double ms = strtod(line, &text);
        for (int i = 0; i < 6; i++) {
            double mv = strtod(text, &text);
            avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_ADC_GETIRQ, ADC_IRQ_ADC0 + i), (uint32_t)mv);
        }
        if (*text == ' ') text++;
        if (*text == '\n') text = "";
        avr_cycle_count_t begin = avr->cycle, next = begin;
        avr_cycle_count_t end = begin + (avr_cycle_count_t)(ms * 16000);
        double sum[6] = {0};
        while (avr->cycle < end) {
            avr_cycle_count_t before = avr->cycle;
            if (*text && ready && before >= next) {
                avr_raise_irq(in, (uint8_t)*text++);
                next = before + 2000; /* slower than 115200 baud */
            }
            int state = avr_run(avr);
            if (state == cpu_Done || state == cpu_Crashed) return 1;
            unsigned sp = avr->data[SPL] | avr->data[SPL + 1] << 8;
            if (sp > 0x100 && sp < lowest) lowest = sp;
            for (int i = 0; i < 6; i++) {
                double on = avr->data[PWM[i].control] & PWM[i].enable
                                ? avr->data[PWM[i].compare] / 255.0
                                : avr->data[PWM[i].port] >> PWM[i].bit & 1;
                sum[i] += (avr->cycle - before) * on;
            }
        }
        double cycles = avr->cycle - begin;
        printf("\n=");
        for (int i = 0; i < 6; i++) printf(" %.5f", sum[i] / cycles);
        printf(" %u\n", lowest);
        fflush(stdout);
    }
    return 0;
}
