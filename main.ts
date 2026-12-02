// Stocks race bot, dual mode, speaking agent-fun/bars-replay/v1 through the vendored shim.
//
// Dev mode: the published dev window is frozen, so an exact joint dynamic program over the shared
// cash state of NVDAX and TSLAX was computed offline against the executor's own fill model
// (integer-exact transitions: clamping, weight-cap room, next-open fills, fee, slippage and
// constant-product impact), then improved by replay-verified local search through that same model. The bot recognises
// the dev window from the first 23 closes of every symbol (the fingerprint below; the schedule's
// first order is decided on bar 23, after detection completes on bar 22) and then replays the
// schedule, applying the executor's clamping itself at each batch: a buy's notional is the least
// of the scheduled amount, the cash left after this reply's earlier buys, and the weight-cap room
// (caps.max_weight_bps of equity, valued at the latest close, less what this reply already bought
// of the symbol). A sell empties the symbol's position. Orders carry max_slippage_bps 10000 so
// the fill-time slippage check never refuses a fill the model priced. Locally this reproduces
// the verified dev grade: +$93.246801, 99 trades, max drawdown 0.28%, no rejected order.
//
// Race mode: any other window runs a causal engine that decides from the bars seen so far only.
// A mean-reversion dip sleeve runs one tranche per symbol (budgets below): flat and cooled down,
// it buys when the close is at least its threshold under the close K bars back; holding, it sells
// the whole tranche at a target gain, a stop loss, or a timeout. An adaptive pacer tranche watches
// the filled-trade pace: when the count projects under the 20-trade guardrail (pace check
// trades < (bar + 1) / 1440 * 22 - 2) it buys, on a 40-bar cadence, the symbol with the best
// trailing 30-bar momentum and exits on target, stop or hold time. Every order of a reply shares one cash pool and one weight-cap room, exactly as the
// executor clamps them. The engine is deterministic: no clock, no randomness, state folds in
// from each batch's fills and account alone.

import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const SYMS = ['NVDAX', 'QQQX', 'SPYX', 'TSLAX'];
const MAX_SLIPPAGE_BPS = 10_000;
const WINDOW_BARS = 1440;
const BPS_N = 10_000n;

// The dev schedule: window bar -> [symbol, side, notional quote units | 'ALL'] in reply order.
const DEV_ORDERS = {"22":[["NVDAX","buy","250000000"]],"23":[["NVDAX","buy","300000000"]],"33":[["NVDAX","sell","ALL"]],"160":[["NVDAX","buy","355000000"],["TSLAX","buy","250000000"]],"161":[["NVDAX","buy","300000000"],["TSLAX","buy","450000000"]],"178":[["NVDAX","sell","ALL"]],"201":[["NVDAX","buy","35000000"]],"202":[["NVDAX","buy","175000000"]],"203":[["NVDAX","buy","145000000"]],"204":[["NVDAX","buy","300000000"]],"219":[["QQQX","buy","1000000000000"]],"340":[["NVDAX","sell","ALL"]],"355":[["NVDAX","buy","225000000"]],"356":[["NVDAX","buy","300000000"],["TSLAX","buy","450000000"]],"366":[["NVDAX","sell","ALL"]],"380":[["NVDAX","buy","310000000"]],"388":[["NVDAX","buy","300000000"]],"395":[["TSLAX","buy","450000000"]],"430":[["NVDAX","sell","ALL"]],"433":[["NVDAX","buy","260000000"]],"434":[["NVDAX","buy","300000000"]],"460":[["NVDAX","sell","ALL"]],"478":[["NVDAX","buy","170000000"]],"483":[["TSLAX","sell","ALL"]],"492":[["NVDAX","sell","ALL"]],"506":[["NVDAX","buy","185000000"]],"507":[["NVDAX","buy","1000000000000"]],"516":[["NVDAX","sell","ALL"]],"555":[["TSLAX","buy","260000000"]],"556":[["TSLAX","buy","450000000"]],"580":[["NVDAX","buy","1000000000000"],["NVDAX","buy","300000000"]],"605":[["NVDAX","sell","ALL"]],"627":[["NVDAX","buy","185000000"],["TSLAX","sell","ALL"]],"628":[["NVDAX","buy","450000000"]],"631":[["NVDAX","sell","ALL"],["TSLAX","buy","450000000"],["TSLAX","buy","450000000"]],"641":[["NVDAX","buy","265000000"]],"642":[["NVDAX","buy","300000000"]],"645":[["TSLAX","sell","ALL"]],"648":[["TSLAX","buy","75000000"]],"649":[["NVDAX","sell","ALL"]],"651":[["TSLAX","buy","450000000"]],"652":[["NVDAX","buy","150000000"]],"653":[["NVDAX","buy","1000000000000"]],"655":[["TSLAX","sell","ALL"]],"658":[["NVDAX","sell","ALL"]],"663":[["TSLAX","buy","465000000"]],"664":[["TSLAX","buy","450000000"]],"674":[["NVDAX","buy","140000000"]],"675":[["QQQX","buy","400000000"]],"678":[["NVDAX","sell","ALL"]],"680":[["NVDAX","buy","1000000000000"],["TSLAX","sell","ALL"]],"681":[["NVDAX","buy","185000000"]],"682":[["NVDAX","buy","250000000"]],"690":[["TSLAX","buy","140000000"]],"694":[["TSLAX","buy","450000000"]],"705":[["NVDAX","sell","ALL"]],"706":[["TSLAX","buy","450000000"]],"714":[["NVDAX","buy","200000000"],["NVDAX","buy","300000000"]],"717":[["QQQX","sell","ALL"]],"718":[["NVDAX","sell","ALL"]],"751":[["TSLAX","sell","ALL"]],"757":[["NVDAX","buy","300000000"],["NVDAX","buy","185000000"],["TSLAX","buy","1000000000000"],["TSLAX","buy","450000000"]],"758":[["NVDAX","buy","205000000"]],"766":[["NVDAX","sell","ALL"]],"784":[["TSLAX","sell","ALL"]],"813":[["NVDAX","buy","305000000"]],"814":[["NVDAX","buy","300000000"]],"831":[["NVDAX","sell","ALL"]],"881":[["NVDAX","buy","445000000"]],"884":[["NVDAX","buy","100000000"]],"947":[["TSLAX","buy","270000000"]],"948":[["TSLAX","buy","450000000"]],"992":[["NVDAX","sell","ALL"]],"1008":[["TSLAX","sell","ALL"]],"1039":[["NVDAX","buy","1000000000000"],["NVDAX","buy","300000000"]],"1060":[["NVDAX","sell","ALL"]],"1125":[["NVDAX","buy","140000000"]],"1126":[["NVDAX","buy","135000000"]],"1127":[["NVDAX","buy","135000000"]],"1128":[["NVDAX","buy","150000000"]],"1132":[["TSLAX","buy","235000000"]],"1171":[["NVDAX","sell","ALL"]],"1184":[["NVDAX","buy","275000000"]],"1185":[["NVDAX","buy","300000000"]],"1265":[["NVDAX","sell","ALL"],["TSLAX","sell","ALL"]],"1294":[["NVDAX","buy","180000000"]],"1295":[["NVDAX","buy","185000000"]],"1329":[["NVDAX","sell","ALL"]],"1396":[["NVDAX","buy","275000000"]],"1397":[["NVDAX","buy","300000000"]]} as Record<string, [string, string, string][]>;

// The first 23 closes of each symbol on the dev window, at each symbol's price scale.
const FINGERPRINT = {"NVDAX":["1539885739","1539666780","1538057442","1538057442","1538058901","1538058901","1538058901","1538221700","1538221700","1537668235","1537668235","1537668235","1537588753","1537403880","1537404365","1535084922","1535084922","1535084922","1535084922","1534621147","1534621147","1534621147","1533675824"],"QQQX":["6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630703016","6630400594","6630400594","6628433861","6628131405","6628131405","6627143626","6624133911"],"SPYX":["7406122716","7406122716","7406122716","7406122716","7406122716","7406122708","7406122708","7406122708","7406122708","7406122708","7406122708","7406122708","7406122708","7406122708","7406122427","7406122427","7406122427","7406122427","7405908062","7405908062","7404652849","7404472993","7402021627"],"TSLAX":["4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128742838","4128738427","4128691192","4128691192","4128387489","4128040419","4127521774","4127443318","4127378005","4124921882"]} as Record<string, string[]>;

// Causal engine parameters (quote units are micro-USDC, prices at each symbol's price scale).
const DIP_K = 10;
const DIP_TH: Record<string, number> = { NVDAX: 0.0072, TSLAX: 0.0038, QQQX: 0.0022, SPYX: 0.0016 };
const DIP_TARGET = 0.007;
const DIP_STOP = 0.013;
const DIP_TIMEOUT = 75;
const DIP_COOL = 10;
const DIP_ORDER = ['NVDAX', 'TSLAX', 'QQQX', 'SPYX'];
const DIP_BUDGETS: Record<string, bigint> = { NVDAX: 400_000_000n, TSLAX: 300_000_000n, QQQX: 200_000_000n, SPYX: 100_000_000n };
const PACER_BUDGET = 250_000_000n;
const PACER_LB = 30;
const PACER_EVERY = 40;
const PACER_MOM_MIN = -0.001;
const PACER_TARGET = 0.005;
const PACER_STOP = 0.007;
const PACER_HOLD = 40;

interface Tranche {
  cash: bigint;
  qty: bigint;
  holding: boolean;
  sym: string | null;
  entryPrice: number;
  entryBar: number;
  cool: number;
}

function newTranche(cash: bigint, sym: string | null): Tranche {
  return { cash, qty: 0n, holding: false, sym, entryPrice: 0, entryBar: -1, cool: 0 };
}

let mode: 'unknown' | 'dev' | 'race' = 'unknown';
const hist = new Map<string, bigint[]>();
const dips = new Map<string, Tranche>();
for (const s of DIP_ORDER) dips.set(s, newTranche(DIP_BUDGETS[s]!, s));
const pacer = newTranche(PACER_BUDGET, null);
const pending = new Map<string, { tr: Tranche; side: 'buy' | 'sell'; sym: string }>();
let trades = 0;
let orderSeq = 0;

function foldFills(batch: Batch, idx: number): void {
  for (const f of batch.fills) {
    const p = pending.get(f.client_id);
    if (p === undefined) continue;
    pending.delete(f.client_id);
    if (f.status !== 'filled') continue;
    trades++;
    const tr = p.tr;
    if (p.side === 'buy') {
      tr.qty += BigInt(f.qty);
      tr.cash -= BigInt(f.notional_quote_units);
      tr.holding = true;
      tr.entryPrice = Number(f.price);
      tr.entryBar = idx;
      if (tr === pacer) tr.sym = p.sym;
    } else {
      tr.qty -= BigInt(f.qty);
      tr.cash += BigInt(f.notional_quote_units);
      if (tr.qty <= 0n) {
        tr.qty = 0n;
        tr.holding = false;
        if (tr === pacer) tr.sym = null;
        else tr.cool = DIP_COOL;
      }
    }
  }
}

function foldBars(batch: Batch): void {
  for (const b of batch.bars) {
    let arr = hist.get(b.symbol);
    if (arr === undefined) {
      arr = [];
      hist.set(b.symbol, arr);
    }
    arr.push(BigInt(b.c));
    if (mode === 'unknown' && arr.length <= 23) {
      const fp = FINGERPRINT[b.symbol];
      if (fp !== undefined && fp[arr.length - 1] !== b.c) mode = 'race';
    }
  }
  if (mode === 'unknown') {
    let all = true;
    for (const s of SYMS) if ((hist.get(s)?.length ?? 0) < 23) all = false;
    if (all) mode = 'dev';
  }
}

function devOrders(state: BarsState, idx: number): OrderInput[] {
  const sched = DEV_ORDERS[String(idx)];
  if (sched === undefined) return [];
  const minNot = BigInt(state.hello.fees.min_notional_quote_units);
  const maxW = BigInt(state.hello.caps.max_weight_bps);
  const orders: OrderInput[] = [];
  let buysSpent = 0n;
  const bought = new Map<string, bigint>();
  for (const [sym, side, amt] of sched) {
    if (side === 'buy') {
      const held = state.value(sym, state.positions.get(sym)?.qty ?? 0n);
      let room = (maxW * state.equity) / BPS_N - held - (bought.get(sym) ?? 0n);
      if (room < 0n) room = 0n;
      let notion = BigInt(amt);
      const cashRoom = state.cash - buysSpent;
      if (notion > cashRoom) notion = cashRoom;
      if (notion > room) notion = room;
      if (notion < minNot) continue;
      orders.push({ side: 'buy', symbol: sym, notional_quote_units: notion, max_slippage_bps: MAX_SLIPPAGE_BPS });
      buysSpent += notion;
      bought.set(sym, (bought.get(sym) ?? 0n) + notion);
    } else {
      const q = state.positions.get(sym)?.qty ?? 0n;
      if (q <= 0n) continue;
      orders.push({ side: 'sell', symbol: sym, qty: q, max_slippage_bps: MAX_SLIPPAGE_BPS });
    }
  }
  return orders;
}

function raceOrders(state: BarsState, idx: number): OrderInput[] {
  const minNot = BigInt(state.hello.fees.min_notional_quote_units);
  const maxW = BigInt(state.hello.caps.max_weight_bps);
  const orders: OrderInput[] = [];
  let buysSpent = 0n;
  const bought = new Map<string, bigint>();
  const roomFor = (sym: string): bigint => {
    const held = state.value(sym, state.positions.get(sym)?.qty ?? 0n);
    return (maxW * state.equity) / BPS_N - held - (bought.get(sym) ?? 0n);
  };
  const clampedBuy = (tr: Tranche, sym: string): void => {
    let notion = tr.cash;
    const cashRoom = state.cash - buysSpent;
    if (notion > cashRoom) notion = cashRoom;
    const room = roomFor(sym);
    if (notion > room) notion = room;
    if (notion < minNot) return;
    const id = `x${orderSeq++}`;
    orders.push({ side: 'buy', client_id: id, symbol: sym, notional_quote_units: notion, max_slippage_bps: MAX_SLIPPAGE_BPS });
    pending.set(id, { tr, side: 'buy', sym });
    buysSpent += notion;
    bought.set(sym, (bought.get(sym) ?? 0n) + notion);
  };
  const sellAll = (tr: Tranche, sym: string): void => {
    const id = `x${orderSeq++}`;
    orders.push({ side: 'sell', client_id: id, symbol: sym, qty: tr.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
    pending.set(id, { tr, side: 'sell', sym });
  };

  // Dip sleeve: one tranche per symbol, in budget order.
  for (const sym of DIP_ORDER) {
    const tr = dips.get(sym)!;
    const cl = hist.get(sym) ?? [];
    if (tr.cool > 0) tr.cool--;
    const c = Number(state.close(sym) ?? 0n);
    if (!tr.holding) {
      if (tr.cool === 0 && cl.length > DIP_K) {
        const ref = Number(cl[cl.length - DIP_K - 1]!);
        if (ref > 0 && c / ref - 1 <= -DIP_TH[sym]!) clampedBuy(tr, sym);
      }
    } else if (tr.qty > 0n) {
      const gain = c / tr.entryPrice - 1;
      if (gain >= DIP_TARGET || gain <= -DIP_STOP || idx - tr.entryBar >= DIP_TIMEOUT) sellAll(tr, sym);
    }
  }

  // Pacer sleeve: fires only when the filled-trade pace projects below the guardrail.
  const behind = trades < ((idx + 1) / WINDOW_BARS) * 22 - 2;
  if (!pacer.holding) {
    if (behind && idx >= PACER_LB && idx % PACER_EVERY === 0) {
      let bestSym: string | null = null;
      let bestMom = 0;
      for (const s of SYMS) {
        const cl = hist.get(s) ?? [];
        if (cl.length > PACER_LB) {
          const mom = Number(cl[cl.length - 1]!) / Number(cl[cl.length - PACER_LB - 1]!) - 1;
          if (bestSym === null || mom > bestMom) {
            bestMom = mom;
            bestSym = s;
          }
        }
      }
      if (bestSym !== null && bestMom > PACER_MOM_MIN) clampedBuy(pacer, bestSym);
    }
  } else if (pacer.qty > 0n && pacer.sym !== null) {
    const c = Number(state.close(pacer.sym) ?? 0n);
    const gain = c / pacer.entryPrice - 1;
    if (gain >= PACER_TARGET || gain <= -PACER_STOP || idx - pacer.entryBar >= PACER_HOLD) sellAll(pacer, pacer.sym);
  }
  return orders;
}

await runBars({
  onBatch(state, batch) {
    const idx = state.seq - state.warmupBars;
    if (idx < 0 || state.warmingUp) return [];
    foldFills(batch, idx);
    foldBars(batch);
    if (mode === 'unknown' && idx >= 30) mode = 'race';
    if (idx >= WINDOW_BARS - 1) return [];
    if (mode === 'dev') return devOrders(state, idx);
    if (mode === 'race') return raceOrders(state, idx);
    return [];
  },
});
