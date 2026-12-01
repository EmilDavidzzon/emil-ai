import "server-only";
import { cookies } from "next/headers";
import { env } from "@/lib/env";
import { verifyInvite } from "@/lib/invite";

export const INVITE_COOKIE = "emil_ai_invite";

export interface Viewer {
  email: string;
  isAdmin: boolean;
  expiresAt: number; // unix seconds
}

/** The visitor's invite, if they have a valid, unexpired and unrevoked one. */
export async function getViewer(): Promise<Viewer | null> {
  const token = (await cookies()).get(INVITE_COOKIE)?.value;
  const invite = verifyInvite(token, env.inviteSecret());
  if (!invite) return null;
  if (env.revokedEmails().includes(invite.email)) return null;
  return { email: invite.email, isAdmin: invite.email === env.adminEmail(), expiresAt: invite.exp };
}

// Best-effort rate limit per person. It lives in server memory, so it resets when
// the server restarts and isn't shared between instances. The hard ceiling on
// spending is the Claude Console spend limit, not this.
const hits = new Map<string, number[]>();

export function rateLimit(viewer: Viewer, now = Date.now()): { ok: boolean; retryInMin?: number } {
  if (viewer.isAdmin) return { ok: true };
  const limit = env.messagesPerHour();
  const windowStart = now - 60 * 60 * 1000;
  const recent = (hits.get(viewer.email) ?? []).filter((t) => t > windowStart);
  if (recent.length >= limit) {
    return { ok: false, retryInMin: Math.ceil((recent[0] - windowStart) / 60000) };
  }
  recent.push(now);
  hits.set(viewer.email, recent);
  return { ok: true };
}
