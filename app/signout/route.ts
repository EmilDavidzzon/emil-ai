import { NextResponse, type NextRequest } from "next/server";
import { INVITE_COOKIE } from "@/lib/access";

export async function POST(request: NextRequest) {
  const res = NextResponse.redirect(new URL("/", request.url), { status: 303 });
  res.cookies.delete(INVITE_COOKIE);
  return res;
}
