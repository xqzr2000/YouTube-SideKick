// The side panel: runs a compute when it opens, shows progress, then 10 cards.
// Click a card → the video plays in the same tab, the click is logged, and the panel
// recomputes for that video. 👎 → a note is required; it goes to profile.md and applies from
// the next compute (this list doesn't change).
//
// M8a: each time a list is put on screen the panel sends a slate_rendered event with a new
// exposure_id, and clicks and 👎 carry that exposure_id and the card's rank (see lib/events).
import './style.css';
import { Api, BackendError, type Card, type Job, type Trigger, waitForJob } from '@/lib/api';
import {
  type DownvoteEvent,
  EventSender,
  type Exposure,
  type PanelEvent,
  clickEvent,
  downvoteEvent,
  renderSlate,
} from '@/lib/events';
import { DEFAULT_BACKEND, formatDuration } from '@/lib/format';
import { type TabItem, videoIdFromUrl } from '@/lib/upnext';

interface PageInfo {
  tabId?: number;
  videoId: string | null;
  upnext: TabItem[];
}

const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const statusEl = el<HTMLElement>('status');
const cardsEl = el<HTMLOListElement>('cards');
const currentEl = el<HTMLParagraphElement>('current');

let run = 0; // bumped by every new compute; older polling loops stop updating the panel
let tabId: number | undefined;

const sleep = (ms: number) => new Promise<void>((res) => setTimeout(res, ms));

async function backend(): Promise<Api> {
  const { backendUrl } = await browser.storage.local.get('backendUrl');
  return new Api((backendUrl as string | undefined) || DEFAULT_BACKEND);
}

// Events that couldn't be sent wait in extension storage and go out when the panel next opens.
const events = new EventSender(async (e) => (await backend()).event(e), {
  async load() {
    const { pendingEvents } = await browser.storage.local.get('pendingEvents');
    return (pendingEvents as PanelEvent[] | undefined) ?? [];
  },
  async save(list) {
    await browser.storage.local.set({ pendingEvents: list });
  },
});

async function askTab(id: number): Promise<{ videoId: string | null; upnext: TabItem[] } | null> {
  try {
    return await browser.tabs.sendMessage(id, { type: 'sidekick:read-page' });
  } catch {
    return null; // no content script yet (tab opened before the extension was loaded)
  }
}

async function readActiveTab(): Promise<PageInfo> {
  const [tab] = await browser.tabs.query({ active: true, currentWindow: true });
  const videoId = videoIdFromUrl(tab?.url);
  if (tab?.id == null || !videoId) {
    const { lastVideo } = await browser.storage.local.get('lastVideo');
    return { tabId: tab?.id, videoId: (lastVideo as string | undefined) ?? null, upnext: [] };
  }
  const r = await askTab(tab.id);
  return { tabId: tab.id, videoId: r?.videoId ?? videoId, upnext: r?.upnext ?? [] };
}

/** After navigating, wait for the new page's up-next to render (up to ~12 s). */
async function readAfterNavigation(id: number, videoId: string): Promise<TabItem[]> {
  let best: TabItem[] = [];
  for (let i = 0; i < 12; i++) {
    await sleep(1000);
    const r = await askTab(id);
    if (r?.videoId !== videoId) continue;
    if (r.upnext.length > best.length) best = r.upnext;
    if (best.length >= 10 || (i >= 6 && best.length > 0)) break;
  }
  return best;
}

function setStatus(html: Node[] | string, cls = ''): void {
  statusEl.className = `status ${cls}`.trim();
  statusEl.replaceChildren(...(typeof html === 'string' ? [document.createTextNode(html)] : html));
}

function node<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  cls = '',
  text = '',
): HTMLElementTagNameMap[K] {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text) n.textContent = text;
  return n;
}

function renderProgress(j: Job): void {
  const head = node(
    'p',
    'progress-head',
    j.status === 'queued'
      ? 'Waiting for the previous compute to finish…'
      : `Working… ${Math.round(j.elapsed_s ?? 0)} s`,
  );
  const list = node('ul', 'steps');
  for (const s of j.steps) list.append(node('li', '', s.text));
  setStatus([head, list], 'busy');
}

function renderJob(j: Job): void {
  if (j.current_title) currentEl.textContent = `Next to: ${j.current_title}`;
  switch (j.status) {
    case 'queued':
    case 'running':
      cardsEl.replaceChildren();
      renderProgress(j);
      return;
    case 'done':
      setStatus(j.cards.length ? '' : 'No videos survived the filters this time. Try Refresh.');
      renderCards(j);
      return;
    case 'empty':
    case 'none':
      currentEl.textContent = '';
      cardsEl.replaceChildren();
      setStatus('Open a YouTube video, then SideKick picks the next ten.');
      return;
    case 'blocked':
      setStatus(`YouTube asked for a pause: ${j.error ?? ''} Try again later.`, 'error');
      return;
    case 'error':
      setStatus(`The compute failed: ${j.error ?? 'unknown error'}`, 'error');
      return;
    case 'superseded':
      return;
  }
}

/** Put a finished job's cards on screen: one presentation, one exposure, one event. */
function renderCards(j: Job): void {
  const { exposure, event } = renderSlate(j);
  cardsEl.replaceChildren(...j.cards.map((c) => cardNode(c, exposure)));
  void events.send(event);
}

function cardNode(c: Card, x: Exposure): HTMLLIElement {
  const li = node('li', 'card');
  const open = node('button', 'open');
  open.type = 'button';
  open.title = c.title;
  const img = node('img', 'thumb');
  img.src = c.thumbnail;
  img.alt = '';
  img.loading = 'lazy';
  const meta = node('span', 'meta');
  meta.append(
    node('span', 'title', c.title),
    node('span', 'sub', [c.channel, formatDuration(c.duration_s)].filter(Boolean).join(' · ')),
  );
  open.append(img, meta);
  open.addEventListener('click', () => void openCard(c, x));

  const down = node('button', 'down', '👎');
  down.type = 'button';
  down.title = "Don't show me videos like this (a note is required)";
  const form = noteForm(c, x, li);
  down.addEventListener('click', () => {
    form.hidden = !form.hidden;
    li.classList.toggle('noting', !form.hidden);
    if (!form.hidden) form.querySelector('textarea')?.focus();
  });
  li.append(open, down, form);
  return li;
}

function noteForm(c: Card, x: Exposure, li: HTMLLIElement): HTMLFormElement {
  const form = node('form', 'note');
  form.hidden = true;
  const ta = node('textarea');
  ta.placeholder = 'Why not this one? (required, saved to your profile)';
  ta.rows = 2;
  const save = node('button', '', 'Save');
  save.type = 'submit';
  save.disabled = true;
  const cancel = node('button', 'link', 'Cancel');
  cancel.type = 'button';
  const msg = node('span', 'msg');
  form.append(ta, save, cancel, msg);
  let attempt: DownvoteEvent | null = null;
  ta.addEventListener('input', () => (save.disabled = !ta.value.trim()));
  cancel.addEventListener('click', () => {
    form.hidden = true;
    ta.value = '';
    save.disabled = true;
    li.classList.remove('noting');
  });
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const note = ta.value.trim();
    if (!note) return;
    save.disabled = true;
    // Saving the same note again reuses the event id, so a retry can't add a second 👎.
    if (attempt?.note !== note) attempt = downvoteEvent(x, c, note);
    const r = await events.send(attempt, { queue: false });
    if (r === 'sent') {
      li.classList.remove('noting');
      li.classList.add('downvoted');
      form.replaceChildren(node('span', 'msg', 'Saved to your profile. Applies from the next refresh.'));
      return;
    }
    msg.textContent =
      r === 'rejected'
        ? 'The backend refused this 👎 (see the browser console).'
        : "Couldn't reach the backend. Is `just dev` running? Try Save again.";
    save.disabled = false;
  });
  return form;
}

async function openCard(c: Card, x: Exposure): Promise<void> {
  const my = ++run;
  // Record the click against this slate before the recompute replaces it. If the backend is
  // down, the event is kept and sent later; either way this takes at most about a second.
  await events.send(clickEvent(x, c));
  if (tabId == null) tabId = (await browser.tabs.query({ active: true, currentWindow: true }))[0]?.id;
  if (tabId == null) return;
  await browser.tabs.update(tabId, { url: `https://www.youtube.com/watch?v=${c.video_id}` });
  currentEl.textContent = `Next to: ${c.title}`;
  cardsEl.replaceChildren();
  setStatus('Opening the video…', 'busy');
  const upnext = await readAfterNavigation(tabId, c.video_id);
  if (my !== run) return;
  await compute('click', { tabId, videoId: c.video_id, upnext });
}

async function compute(trigger: Trigger, given?: PageInfo): Promise<void> {
  const my = ++run;
  try {
    const page = given ?? (await readActiveTab());
    if (page.tabId != null) tabId = page.tabId;
    if (my !== run) return;
    setStatus('Starting…', 'busy');
    const api = await backend();
    const first = await api.startCompute(page.videoId, page.upnext, trigger);
    await waitForJob(api, first, (j) => my === run && renderJob(j), {
      cancelled: () => my !== run,
    });
  } catch (e) {
    if (my !== run) return;
    setStatus(e instanceof BackendError ? e.message : `Unexpected error: ${String(e)}`, 'error');
  }
}

el<HTMLButtonElement>('refresh').addEventListener('click', () => void compute('refresh'));
el<HTMLButtonElement>('settings').addEventListener('click', () => browser.runtime.openOptionsPage());
browser.runtime.onMessage.addListener((msg) => {
  if ((msg as { type?: string })?.type === 'sidekick:open') void events.flush();
void compute('open');
});

void events.flush();
void compute('open');
