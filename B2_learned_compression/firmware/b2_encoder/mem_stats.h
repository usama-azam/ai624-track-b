// SRAM accounting on the Nano 33 BLE (nRF52840, Mbed OS core).
//   static : .data + .bss from linker symbols (includes the learning arena and
//            the RTOS main-thread stack, which Mbed allocates statically)
//   heap   : newlib mallinfo().arena = peak sbrk() growth (high-water mark)
//   stack  : main-thread stack painted at boot, high-water mark measured
#pragma once
#include <Arduino.h>

struct MemReport {
  uint32_t ram_total, data_bss, heap_peak, heap_in_use, free_now;
  uint32_t stack_size, stack_peak, isr_stack;
};

void mem_paint_stack();          // call first thing in setup()
MemReport mem_report();
void mem_print_json(Stream& s, const char* tag);
