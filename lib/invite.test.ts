import { test } from "node:test";
import assert from "node:assert/strict";
import { createInvite, verifyInvite } from "./invite";

const SECRET = "a".repeat(64);

test("a fresh invite verifies and carries the email in lower case", () => {
  const t = createInvite("Recruiter@Company.com", 30, SECRET);
  assert.equal(verifyInvite(t, SECRET)?.email, "recruiter@company.com");
});

test("tampering with the payload or using another secret fails", () => {
  const t = createInvite("a@b.com", 30, SECRET);
  const [payload, sig] = t.split(".");
  const forged = Buffer.from(JSON.stringify({ e: "admin@b.com", exp: 9_999_999_999 })).toString("base64url");
  assert.equal(verifyInvite(`${forged}.${sig}`, SECRET), null);
  assert.equal(verifyInvite(`${payload}.${sig}x`, SECRET), null);
  assert.equal(verifyInvite(t, "b".repeat(64)), null);
  assert.equal(verifyInvite("garbage", SECRET), null);
  assert.equal(verifyInvite(undefined, SECRET), null);
});

test("expired invites fail", () => {
  const t = createInvite("a@b.com", 1, SECRET, Date.now() - 2 * 86400_000);
  assert.equal(verifyInvite(t, SECRET), null);
});
