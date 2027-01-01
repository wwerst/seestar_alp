import fs from "node:fs";
import { vi } from "vitest";

// Exercise the actual inline key handlers without booting the rest of the
// calibration page (video, target catalogue and unrelated pollers).
function setupJog(fetch) {
  const page = fs.readFileSync("templates/calibrate_rotation.html", "utf8");
  const handlers = page.slice(
    page.indexOf("const heldKeys ="),
    page.indexOf("async function postAction("),
  );
  const doc = new EventTarget();
  const win = new EventTarget();
  const setup = new Function("document", "window", "fetch", `
    const state = {stepDeg: 0.1};
    const motionState = {active: true, jog_id: "session", jog_seq: 0};
    const motionRoot = "/motion", JOG_SPEED_BY_STEP = {0.1: 4};
    ${handlers}
  `);
  setup(doc, win, fetch);
  return {
    press: () => doc.dispatchEvent(new KeyboardEvent("keydown", {key: "ArrowRight"})),
    release: () => doc.dispatchEvent(new KeyboardEvent("keyup", {key: "ArrowRight"})),
    blur: () => win.dispatchEvent(new Event("blur")),
  };
}

describe("Calibration arrow-key jog", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("renews only while held and sequences release after the last jog", async () => {
    const fetch = vi.fn().mockResolvedValue({ok: true});
    const keys = setupJog(fetch);
    keys.press();
    await vi.advanceTimersByTimeAsync(510);
    keys.release();
    await vi.advanceTimersByTimeAsync(2000);
    expect(fetch.mock.calls.map(([url, params]) => {
      const {jog_id, jog_seq, az_degs} = JSON.parse(params.body);
      return [url, jog_id, jog_seq, az_degs];
    })).toEqual([
      ["/motion/jog", "session", 1, 4],
      ["/motion/jog", "session", 2, 4],
      ["/motion/jog", "session", 3, 4],
      ["/motion/freeze", "session", 4, 0],
    ]);
  });

  it("freezes on blur and ignores a delayed successful response", async () => {
    let respond;
    const fetch = vi.fn().mockResolvedValue({ok: true});
    fetch.mockReturnValueOnce(new Promise((resolve) => { respond = resolve; }));
    const keys = setupJog(fetch);
    keys.press();
    await vi.advanceTimersByTimeAsync(500);
    expect(fetch).toHaveBeenCalledTimes(1);
    keys.blur();
    expect(fetch.mock.calls[1][0]).toBe("/motion/freeze");
    respond({ok: true});
    await vi.advanceTimersByTimeAsync(2000);
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});
