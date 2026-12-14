import { describe, expect, it, vi } from 'vitest';
import { Api, BackendError, type Card, type Job } from '../lib/api';
import {
  type Clock,
  EventSender,
  MAX_PENDING,
  MemoryStore,
  type PanelEvent,
  clickEvent,
  downvoteEvent,
  renderSlate,
  retryable,
} from '../lib/events';

const card = (video_id: string, rank: number): Card => ({
  video_id,
  title: `t ${rank}`,
  channel: 'c',
  duration_s: 60,
  thumbnail: 'https://i.ytimg.com/x',
  rank,
});

const job: Job = {
  job_id: 'j1',
  video_id: 'bFZ-0FH5hfs',
  trigger: 'refresh',
  status: 'done',
  steps: [],
  compute_id: '20261214T190000Z-abcdef',
  policy_version: 'v0;caps=lecture:none,other:none;mmr=off',
  cards: [card('AAAAAAAAAA1', 1), card('AAAAAAAAAA2', 2), card('AAAAAAAAAA3', 3)],
};

function counter(): Clock {
  let n = 0;
  return { id: () => `id-0000000${++n}`, now: () => '2026-12-14T19:00:00.000Z' };
}

describe('building events', () => {
  it('gives each presentation its own exposure and records the shown order', () => {
    const clock = counter();
    const a = renderSlate(job, clock);
    const b = renderSlate(job, clock);
    expect(a.exposure.exposure_id).not.toBe(b.exposure.exposure_id);
    expect(a.event).toEqual({
      event_id: 'id-00000002',
      event_version: 1,
      event_type: 'slate_rendered',
      client_ts: '2026-12-14T19:00:00.000Z',
      exposure_id: 'id-00000001',
      compute_id: job.compute_id,
      policy_version: job.policy_version,
      trigger: 'refresh',
      current_video_id: 'bFZ-0FH5hfs',
      video_ids: ['AAAAAAAAAA1', 'AAAAAAAAAA2', 'AAAAAAAAAA3'],
    });
  });

  it('ties clicks and 👎 to the exposure and the rank as shown', () => {
    const clock = counter();
    const { exposure } = renderSlate(job, clock);
    const c = clickEvent(exposure, job.cards[1]!, clock);
    expect(c).toMatchObject({ event_type: 'click', exposure_id: exposure.exposure_id, video_id: 'AAAAAAAAAA2', rank: 2 });
    const d = downvoteEvent(exposure, card('AAAAAAAAAA3', 9), 'too long', clock);
    expect(d).toMatchObject({ event_type: 'downvote', rank: 3, note: 'too long' }); // position, not the backend's rank
    expect(new Set([c.event_id, d.event_id]).size).toBe(2);
  });

  it('leaves an unknown trigger out', () => {
    expect(renderSlate({ ...job, trigger: 'cli' }, counter()).event.trigger).toBeNull();
  });
});

describe('EventSender', () => {
  const noSleep = async () => {};
  const offline = () => new BackendError("Can't reach the backend");
  const ev = (n: number): PanelEvent => clickEvent(renderSlate(job, counter()).exposure, job.cards[0]!, {
    id: () => `id-click-${n}`,
    now: () => '2026-12-14T19:00:00.000Z',
  });

  it('retries with the same event id, then succeeds', async () => {
    const seen: string[] = [];
    const post = vi.fn(async (e: PanelEvent) => {
      seen.push(e.event_id);
      if (seen.length < 3) throw offline();
    });
    const s = new EventSender(post, new MemoryStore(), { sleep: noSleep });
    expect(await s.send(ev(1))).toBe('sent');
    expect(seen).toEqual(['id-click-1', 'id-click-1', 'id-click-1']);
  });

  it('keeps an event while the backend is down and sends it on flush', async () => {
    let up = false;
    const sent: string[] = [];
    const store = new MemoryStore();
    const s = new EventSender(
      async (e) => {
        if (!up) throw offline();
        sent.push(e.event_id);
      },
      store,
      { sleep: noSleep },
    );
    expect(await s.send(ev(1))).toBe('queued');
    expect(await s.send(ev(1))).toBe('queued'); // the same event isn't kept twice
    expect(await s.send(ev(2))).toBe('queued');
    expect(store.events.map((e) => e.event_id)).toEqual(['id-click-1', 'id-click-2']);
    expect(await s.flush()).toBe(2); // still down: nothing lost
    up = true;
    expect(await s.flush()).toBe(0);
    expect(sent).toEqual(['id-click-1', 'id-click-2']);
  });

  it('does not queue a 👎 the user is waiting for', async () => {
    const store = new MemoryStore();
    const s = new EventSender(async () => Promise.reject(offline()), store, { sleep: noSleep });
    expect(await s.send(ev(1), { queue: false })).toBe('failed');
    expect(store.events).toEqual([]);
  });

  it('drops an event the backend refuses (4xx) without retrying', async () => {
    const post = vi.fn(async () => Promise.reject(new BackendError('conflict', 409)));
    const store = new MemoryStore();
    expect(await new EventSender(post, store, { sleep: noSleep }).send(ev(1))).toBe('rejected');
    expect(post).toHaveBeenCalledTimes(1);
    expect(store.events).toEqual([]);
    expect(retryable(new BackendError('x', 503))).toBe(true);
    expect(retryable(new BackendError('x', 422))).toBe(false);
  });

  it('keeps at most MAX_PENDING events, the newest', async () => {
    const store = new MemoryStore();
    const s = new EventSender(async () => Promise.reject(offline()), store, { retries: 0, sleep: noSleep });
    for (let i = 0; i < MAX_PENDING + 5; i++) await s.send(ev(i));
    expect(store.events).toHaveLength(MAX_PENDING);
    expect(store.events[0]!.event_id).toBe('id-click-5');
  });
});

describe('Api.event', () => {
  it('posts the event as is and passes on the HTTP status', async () => {
    const calls: Array<{ url: string; body: unknown }> = [];
    const responses = [
      { status: 200, body: { ok: true, duplicate: false, profile_line: null } },
      { status: 409, body: { detail: 'already stored' } },
    ];
    const f = (async (url: string, init?: RequestInit) => {
      calls.push({ url, body: JSON.parse(String(init?.body)) });
      const r = responses.shift()!;
      return new Response(JSON.stringify(r.body), { status: r.status });
    }) as unknown as typeof fetch;
    const api = new Api('http://localhost:8000', f);
    const e = ev();
    expect((await api.event(e)).duplicate).toBe(false);
    expect(calls[0]).toEqual({ url: 'http://localhost:8000/events', body: e });
    await expect(api.event(e)).rejects.toMatchObject({ status: 409 });
  });

  function ev(): PanelEvent {
    return renderSlate(job, counter()).event;
  }
});
