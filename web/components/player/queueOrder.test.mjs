import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import test from 'node:test';

const source = stripTypeScriptTypes(readFileSync(new URL('./queueOrder.ts', import.meta.url), 'utf8'));
const { shuffled, shuffleUpcoming, unshuffle, nextIndex, appendToQueue, cycleRepeat } = await import(
  `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`
);

const songs = (...ids) => ids.map((id) => ({ id }));
const ids = (items) => items.map((item) => item.id);
function seeded(seed) {
  let state = seed;
  return () => ((state = (state * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
}

test('shuffling keeps every song exactly once', () => {
  const result = shuffled(songs('a', 'b', 'c', 'd', 'e'), seeded(3));
  assert.deepEqual(ids(result).sort(), ['a', 'b', 'c', 'd', 'e']);
});

test('shuffle on keeps what already played and the current song in place', () => {
  const queue = songs('a', 'b', 'c', 'd', 'e', 'f');
  const result = shuffleUpcoming(queue, 2, seeded(7));
  assert.deepEqual(ids(result.slice(0, 3)), ['a', 'b', 'c']);
  assert.deepEqual(ids(result.slice(3)).sort(), ['d', 'e', 'f']);
});

test('shuffle off returns to the original order after the current song', () => {
  const original = songs('a', 'b', 'c', 'd', 'e');
  const shuffledQueue = songs('a', 'd', 'b', 'e', 'c', 'x');
  const { queue, index } = unshuffle(shuffledQueue, 1, original);
  assert.deepEqual(ids(queue), ['a', 'b', 'c', 'd', 'e', 'x']);
  assert.equal(index, 3);
  assert.equal(queue[index].id, 'd');
});

test('repeat decides what follows the last song', () => {
  assert.equal(nextIndex(3, 0, 'off'), 1);
  assert.equal(nextIndex(3, 2, 'off'), -1);
  assert.equal(nextIndex(3, 2, 'all'), 0);
  assert.equal(nextIndex(3, 1, 'one'), 1);
  assert.equal(nextIndex(3, 1, 'one', { skipped: true }), 2);
  assert.equal(nextIndex(3, 2, 'one', { skipped: true }), 0);
  assert.equal(nextIndex(0, -1, 'all'), -1);
});

test('adding to the queue skips songs already in it', () => {
  assert.deepEqual(ids(appendToQueue(songs('a', 'b'), songs('b', 'c', 'c', 'd'))), ['a', 'b', 'c', 'd']);
});

test('repeat cycles off, all, one', () => {
  assert.deepEqual([cycleRepeat('off'), cycleRepeat('all'), cycleRepeat('one')], ['all', 'one', 'off']);
});
