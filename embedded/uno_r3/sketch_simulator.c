/* An Arduino Uno R3 with a TCLab shield, on simavr. Usage: sketch_simulator program.elf
 *
 * Each line on standard input is `milliseconds mV0 mV2 text`: run that long with these voltages on
 * the sensor pins A0 and A2, after typing the text (may be empty) and a newline on the serial port.
 * The answer is what the program wrote, then a line `= duty3 duty5 sp`: mean duty of the pins 3 and
 * 5, and the lowest stack pointer so far. */
#include <simavr/avr_adc.h>
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>
#include <simavr/sim_irq.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum { PORTD = 0x2b, TCCR0A = 0x44, OCR0B = 0x48, SPL = 0x5d, TCCR2A = 0xb0, OCR2B = 0xb4 };

static int ready = 1;
static void on_output(struct avr_irq_t *irq, uint32_t value, void *param) {
    if (value != '\r') putchar((int)value);
}
static void on_ready(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 1; }
static void on_full(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 0; }
/* simavr would wait in real time. */
static void on_sleep(avr_t *avr, avr_cycle_count_t cycles) {}

/* Duty of a pin whose timer's compare output B drives it when COMxB1 is set. */
static double duty(const avr_t *avr, int control, int compare, int bit) {
    if (avr->data[control] & 0x20) return (avr->data[compare] + 1) / 256.0;
    return avr->data[PORTD] >> bit & 1;
}

int main(int argc, char **argv) {
    elf_firmware_t firmware;
    memset(&firmware, 0, sizeof firmware);
    int out = dup(STDOUT_FILENO); /* the loader writes to standard output */
    dup2(STDERR_FILENO, STDOUT_FILENO);
    if (argc != 2 || elf_read_firmware(argv[1], &firmware)) return 1;
    avr_t *avr = avr_make_mcu_by_name("atmega328p");
    if (!avr) return 1;
    avr_init(avr);
    avr->frequency = 16000000;
    avr->vcc = avr->avcc = 5000;
    avr->aref = 3300;
    avr->log = LOG_ERROR;
    avr->sleep = on_sleep;
    avr_load_firmware(avr, &firmware);
    avr->vcc = avr->avcc = 5000;
    avr->aref = 3300;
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

    char line[200];
    unsigned lowest = 0xffff;
    while (fgets(line, sizeof line, stdin)) {
        double ms, mv0, mv2;
        int at = 0;
        if (sscanf(line, "%lf %lf %lf%n", &ms, &mv0, &mv2, &at) != 3) return 1;
        const char *text = line + at + (line[at] == ' ');
        if (*text == '\n') text = "";
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_ADC_GETIRQ, ADC_IRQ_ADC0), (uint32_t)mv0);
        avr_raise_irq(avr_io_getirq(avr, AVR_IOCTL_ADC_GETIRQ, ADC_IRQ_ADC2), (uint32_t)mv2);
        avr_cycle_count_t begin = avr->cycle, next = begin;
        avr_cycle_count_t end = begin + (avr_cycle_count_t)(ms * 16000);
        double sum3 = 0, sum5 = 0;
        while (avr->cycle < end) {
            avr_cycle_count_t before = avr->cycle;
            if (*text && ready && before >= next) {
                avr_raise_irq(in, (uint8_t)*text++);
                next = before + 2000; /* slower than 115200 baud */
            }
            int state = avr_run(avr);
            if (state == cpu_Done || state == cpu_Crashed) {
                fprintf(stderr, "the simulated chip stopped\n");
                return 1;
            }
            unsigned sp = avr->data[SPL] | avr->data[SPL + 1] << 8;
            if (sp > 0x100 && sp < lowest) lowest = sp;
            sum3 += (avr->cycle - before) * duty(avr, TCCR2A, OCR2B, 3);
            sum5 += (avr->cycle - before) * duty(avr, TCCR0A, OCR0B, 5);
        }
        double cycles = avr->cycle - begin;
        printf("\n= %.6f %.6f %u\n", sum3 / cycles, sum5 / cycles, lowest);
        fflush(stdout);
    }
    return 0;
}
