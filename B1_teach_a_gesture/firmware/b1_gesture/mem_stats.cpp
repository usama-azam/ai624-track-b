// SRAM accounting for the MEM command (see mem_stats.h): static RAM from linker symbols, heap high-water mark
// from mallinfo(), and the main-thread stack peak, found by painting the stack with a pattern at boot and later
// looking for the deepest overwritten word. The same file is used by the B1 and B2 sketches.
#include "mem_stats.h"
#include <mbed.h>
#include <malloc.h>

extern "C" {
extern uint32_t __bss_end__, __end__, __HeapLimit, __StackLimit, __StackTop;
}

static const uint32_t PAINT = 0xC5C5C5C5u;
static uint32_t* g_paint_lo = 0;
static uint32_t* g_paint_hi = 0;
static uint32_t g_stack_size = 0;
static uint32_t g_used_at_paint = 0;

void mem_paint_stack() {
  // Thread-mode code runs on PSP. We know the stack size from the RTOS and
  // assume < 4 KB was in use when this runs (first call in setup()).
  g_stack_size = osThreadGetStackSize(osThreadGetId());
  uint32_t sp = __get_PSP();
  const uint32_t assumed_used = 4096;
  if (g_stack_size <= assumed_used + 512) return;
  g_paint_lo = (uint32_t*)((sp - (g_stack_size - assumed_used)) & ~3u);
  g_paint_hi = (uint32_t*)((sp - 256) & ~3u);
  for (uint32_t* p = g_paint_lo; p < g_paint_hi; p++) *p = PAINT;
  g_used_at_paint = 256;
}

MemReport mem_report() {
  MemReport r;
  const uint32_t ram_start = 0x20000000u;
  r.ram_total = 256u * 1024u;
  r.data_bss = (uint32_t)&__bss_end__ - ram_start;
  struct mallinfo mi = mallinfo();
  r.heap_peak = (uint32_t)mi.arena;
  r.heap_in_use = (uint32_t)mi.uordblks;
  const uint32_t heap_base = (uint32_t)&__end__;
  const uint32_t heap_limit = (uint32_t)&__HeapLimit;
  r.free_now = heap_limit > heap_base + mi.arena ? heap_limit - heap_base - mi.arena : 0;
  r.isr_stack = (uint32_t)&__StackTop - (uint32_t)&__StackLimit;
  r.stack_size = g_stack_size;
  r.stack_peak = 0;
  if (g_paint_lo) {
    uint32_t* p = g_paint_lo;
    while (p < g_paint_hi && *p == PAINT) p++;
    // bytes between the deepest touched word and the painted top + what was above it
    r.stack_peak = (uint32_t)((uint8_t*)g_paint_hi - (uint8_t*)p) + 4096u;
  }
  return r;
}

void mem_print_json(Stream& s, const char* tag) {
  MemReport r = mem_report();
  s.print("MEM {\"tag\":\""); s.print(tag);
  s.print("\",\"ram_total\":"); s.print(r.ram_total);
  s.print(",\"data_bss\":"); s.print(r.data_bss);
  s.print(",\"heap_peak\":"); s.print(r.heap_peak);
  s.print(",\"heap_in_use\":"); s.print(r.heap_in_use);
  s.print(",\"main_stack_size\":"); s.print(r.stack_size);
  s.print(",\"main_stack_peak\":"); s.print(r.stack_peak);
  s.print(",\"isr_stack\":"); s.print(r.isr_stack);
  s.print(",\"free_now\":"); s.print(r.free_now);
  s.println("}");
}
