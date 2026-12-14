// Panel events (M8a): what the side panel actually showed, and what was done with it.
//
// - slate_rendered: one per presentation of a list in the panel, with a new exposure_id.
//   "Rendered" means the list was put on screen; lower cards may be below the fold, so it
//   doesn't mean every card was seen.
// - click / downvote: the card's video, its rank as shown (1-based) and the exposure_id of the
//   slate it was on.
//
// Every event gets a client-generated event_id. The backend stores an id once, so sending the
// same event again (a retry after a timeout) can't inflate counts.
import type { Card, Job, Trigger } from './api';

export const EVENT_VERSION = 1 as const;
export const MAX_PENDING = 200;

interface EventBase {
  event_id: string;
  event_version: typeof EVENT_VERSION;
  client_ts: string;
  exposure_id: string;
  compute_id: string | null;
}

export interface SlateRendered extends EventBase {
  event_type: 'slate_rendered';
  policy_version: string;
  trigger: Trigger | null;
  current_video_id: string | null;
  video_ids: string[];
}

export interface ClickEvent extends EventBase {
  event_type: 'click';
  video_id: string;
  rank: number;
}

export interface DownvoteEvent extends EventBase {
  event_type: 'downvote';
  video_id: string;
  rank: number;
  note: string;
}

export type PanelEvent = SlateRendered | ClickEvent | DownvoteEvent;

/** One presentation of a slate: what a click or 👎 on it refers back to. */
export interface Exposure {
  exposure_id: string;
  compute_id: string | null;
  video_ids: string[];
}

export interface Clock {
  id: () => string;
  now: () => string;
}

export const realClock: Clock = {
  id: () => crypto.randomUUID(),
  now: () => new Date().toISOString(),
};

const TRIGGERS: Trigger[] = ['open', 'refresh', 'click'];

/** A new exposure for a finished job's cards, and the event that records it. */
export function renderSlate(job: Job, clock: Clock = realClock): { exposure: Exposure; event: SlateRendered } {
  const exposure: Exposure = {
    exposure_id: clock.id(),
    compute_id: job.compute_id ?? null,
    video_ids: job.cards.map((c) => c.video_id),
  };
  const trigger = TRIGGERS.includes(job.trigger as Trigger) ? (job.trigger as Trigger) : null;
  const event: SlateRendered = {
    event_id: clock.id(),
    event_version: EVENT_VERSION,
    event_type: 'slate_rendered',
    client_ts: clock.now(),
    exposure_id: exposure.exposure_id,
    compute_id: exposure.compute_id,
    policy_version: job.policy_version ?? '',
    trigger,
    current_video_id: job.video_id,
    video_ids: exposure.video_ids,
  };
  return { exposure, event };
}

/** Rank as shown: the card's position in the exposure (falls back to the backend's rank). */
export function rankIn(exposure: Exposure, card: Card): number {
  const i = exposure.video_ids.indexOf(card.video_id);
  return i >= 0 ? i + 1 : card.rank;
}

export function clickEvent(exposure: Exposure, card: Card, clock: Clock = realClock): ClickEvent {
  return {
    event_id: clock.id(),
    event_version: EVENT_VERSION,
    event_type: 'click',
    client_ts: clock.now(),
    exposure_id: exposure.exposure_id,
    compute_id: exposure.compute_id,
    video_id: card.video_id,
    rank: rankIn(exposure, card),
  };
}

export function downvoteEvent(
  exposure: Exposure,
  card: Card,
  note: string,
  clock: Clock = realClock,
): DownvoteEvent {
  return {
    event_id: clock.id(),
    event_version: EVENT_VERSION,
    event_type: 'downvote',
    client_ts: clock.now(),
    exposure_id: exposure.exposure_id,
    compute_id: exposure.compute_id,
    video_id: card.video_id,
    rank: rankIn(exposure, card),
    note,
  };
}

/** Where events wait while the backend is down (browser.storage.local in the panel). */
export interface PendingStore {
  load(): Promise<PanelEvent[]>;
  save(events: PanelEvent[]): Promise<void>;
}

export class MemoryStore implements PendingStore {
  events: PanelEvent[] = [];
  async load() {
    return [...this.events];
  }
  async save(events: PanelEvent[]) {
    this.events = [...events];
  }
}

/** Posts one event; throws an error with a numeric `status` for HTTP errors and none for
 * network errors (that's how BackendError from api.ts behaves). */
export type PostFn = (e: PanelEvent) => Promise<unknown>;

export type SendResult = 'sent' | 'queued' | 'rejected' | 'failed';

/** Network errors and 5xx are worth retrying; 4xx (a bad or conflicting event) never will be. */
export function retryable(err: unknown): boolean {
  const status = (err as { status?: number } | null)?.status;
  return status == null || status >= 500;
}

export class EventSender {
  constructor(
    private readonly post: PostFn,
    private readonly store: PendingStore,
    private readonly opts: { retries?: number; delayMs?: number; sleep?: (ms: number) => Promise<void> } = {},
  ) {}

  private async attempt(e: PanelEvent): Promise<'sent' | 'rejected' | 'failed'> {
    const retries = this.opts.retries ?? 2;
    const sleep = this.opts.sleep ?? ((ms) => new Promise<void>((res) => setTimeout(res, ms)));
    for (let i = 0; ; i++) {
      try {
        await this.post(e); // the same event_id every time, so a retry is stored once
        return 'sent';
      } catch (err) {
        if (!retryable(err)) {
          console.warn('SideKick: event refused by the backend', e.event_type, err);
          return 'rejected';
        }
        if (i >= retries) return 'failed';
        await sleep((this.opts.delayMs ?? 300) * (i + 1));
      }
    }
  }

  private chain: Promise<unknown> = Promise.resolve();

  /** Run store updates one at a time, so a send and a flush can't overwrite each other. */
  private locked<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.chain.then(fn, fn);
    this.chain = run.catch(() => {});
    return run;
  }

  /** Send now, with a few quick retries. If the backend can't be reached, the event is kept
   * and sent by a later `flush()` (unless `queue: false`, for a 👎 the user must see saved). */
  async send(e: PanelEvent, { queue = true } = {}): Promise<SendResult> {
    const r = await this.attempt(e);
    if (r !== 'failed' || !queue) return r;
    return this.locked(async () => {
      const pending = await this.store.load();
      if (!pending.some((p) => p.event_id === e.event_id)) pending.push(e);
      await this.store.save(pending.slice(-MAX_PENDING));
      return 'queued' as const;
    });
  }

  /** Resend kept events, oldest first, stopping at the first that still can't get through
   * (the backend is down; no point trying the rest now). Returns how many are still waiting. */
  flush(): Promise<number> {
    return this.locked(async () => {
      const pending = await this.store.load();
      let i = 0;
      while (i < pending.length && (await this.attempt(pending[i]!)) !== 'failed') i++;
      const left = pending.slice(i);
      await this.store.save(left);
      return left.length;
    });
  }
}
