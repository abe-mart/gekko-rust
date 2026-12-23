/* Runs a program on a simulated ATmega328P at 16 MHz (simavr) with its serial port connected to
 * standard input and output. Usage: simulator program.elf */
#include <simavr/avr_uart.h>
#include <simavr/sim_avr.h>
#include <simavr/sim_elf.h>
#include <simavr/sim_irq.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int ready = 1, replies = 1; /* wait for a request before the first reply */

static void on_output(struct avr_irq_t *irq, uint32_t value, void *param) {
    putchar((int)value);
    if (value == '\n') {
        fflush(stdout);
        replies++;
    }
}
static void on_ready(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 1; }
static void on_full(struct avr_irq_t *irq, uint32_t value, void *param) { ready = 0; }

int main(int argc, char **argv) {
    elf_firmware_t firmware;
    memset(&firmware, 0, sizeof firmware);
    /* The loader reports to standard output, which belongs to the program's serial port. */
    int serial = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);
    if (argc != 2 || elf_read_firmware(argv[1], &firmware)) return 1;
    avr_t *avr = avr_make_mcu_by_name("atmega328p");
    if (!avr) return 1;
    avr_init(avr);
    avr->frequency = 16000000;
    avr->log = LOG_ERROR;
    avr_load_firmware(avr, &firmware);
    fflush(stdout);
    dup2(serial, STDOUT_FILENO);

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

    char line[1024];
    size_t at = 0, length = 0;
    avr_cycle_count_t next = 100000; /* let the program set its serial port up */
    for (;;) {
        if (at == length && replies) {
            if (!fgets(line, sizeof line, stdin)) return 0;
            at = 0;
            length = strlen(line);
            replies--;
        }
        if (at < length && ready && avr->cycle >= next) {
            avr_raise_irq(in, (uint8_t)line[at++]);
            next = avr->cycle + 400; /* slower than 1 Mbaud, so that no byte is lost */
        }
        int state = avr_run(avr);
        if (state == cpu_Done || state == cpu_Crashed) {
            fprintf(stderr, "the simulated chip stopped\n");
            return 1;
        }
    }
}
