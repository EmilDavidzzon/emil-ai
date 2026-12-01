// Stateless invite links. A token is a small signed payload:
//   base64url({"e": email, "exp": unix seconds}) + "." + base64url(HMAC-SHA256(payload, INVITE_SECRET))
// Nothing is stored anywhere: whoever holds a valid, unexpired, unrevoked token is
// let in as that email. Revoke one person with REVOKED_EMAILS, or everyone by
// changing INVITE_SECRET.
import { createHmac, timingSafeEqual } from "node:crypto";

export interface Invite {
  email: string;
  exp: number; // unix seconds
}

const b64 = (b: Buffer | string) => Buffer.from(b).toString("base64url");
const sign = (payload: string, secret: string) => createHmac("sha256", secret).update(payload).digest();

export function createInvite(email: string, days: number, secret: string, now = Date.now()): string {
  const invite: Invite = { email: email.trim().toLowerCase(), exp: Math.floor(now / 1000) + Math.round(days * 86400) };
  const payload = b64(JSON.stringify({ e: invite.email, exp: invite.exp }));
  return `${payload}.${b64(sign(payload, secret))}`;
}

export function verifyInvite(token: string | undefined, secret: string, now = Date.now()): Invite | null {
  if (!token || token.length > 1000) return null;
  const [payload, sig] = token.split(".");
  if (!payload || !sig) return null;
  const expected = sign(payload, secret);
  const given = Buffer.from(sig, "base64url");
  if (given.length !== expected.length || !timingSafeEqual(given, expected)) return null;
  try {
    const { e, exp } = JSON.parse(Buffer.from(payload, "base64url").toString("utf8"));
    if (typeof e !== "string" || typeof exp !== "number") return null;
    if (exp * 1000 <= now) return null;
    return { email: e, exp };
  } catch {
    return null;
  }
}
