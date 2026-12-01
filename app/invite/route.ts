import { NextResponse, type NextRequest } from "next/server";
import { INVITE_COOKIE } from "@/lib/access";
import { env } from "@/lib/env";
import { verifyInvite } from "@/lib/invite";

// Landing point for invite links: /invite?t=<token>. Stores the token in an
// httpOnly cookie so it isn't readable by page scripts, then goes to the chat.
export async function GET(request: NextRequest) {
  const token = request.nextUrl.searchParams.get("t") ?? undefined;
  const invite = verifyInvite(token, env.inviteSecret());
  if (!invite || env.revokedEmails().includes(invite.email)) {
    return NextResponse.redirect(new URL("/access?invite=invalid", request.url));
  }
  const res = NextResponse.redirect(new URL("/", request.url));
  res.cookies.set(INVITE_COOKIE, token!, {
    httpOnly: true,
    secure: process.env.NODE_ENV === "production",
    sameSite: "lax",
    path: "/",
    expires: new Date(invite.exp * 1000),
  });
  return res;
}
