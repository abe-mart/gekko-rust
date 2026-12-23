/* Arduino Uno R4 (Renesas RA4M1): 256 KiB flash of which the bootloader takes the first 16 KiB,
   32 KiB RAM (ArduinoCore-renesas, variants/MINIMA/memory_regions.ld).
   The emulated board boots from address 0, so FLASH starts there; on a real R4 it starts at
   0x4000. The lengths are the real ones, so a program that does not fit fails to link. */
MEMORY
{
  FLASH : ORIGIN = 0x00000000, LENGTH = 240K
  RAM   : ORIGIN = 0x20000000, LENGTH = 32K
}
