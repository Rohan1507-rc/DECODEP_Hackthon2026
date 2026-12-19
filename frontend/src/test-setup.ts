import "@testing-library/jest-dom/vitest";

// Recharts ResponsiveContainer relies on ResizeObserver in jsdom.
class MockResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver;
