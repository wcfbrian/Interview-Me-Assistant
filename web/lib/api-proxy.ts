const FORWARDED_RESPONSE_HEADERS = [
  "cache-control",
  "content-type",
  "x-accel-buffering",
];

export async function forwardToApi(
  request: Request,
  path: string,
): Promise<Response> {
  const apiBaseUrl = process.env.API_BASE_URL?.trim();
  if (!apiBaseUrl) {
    return Response.json(
      { detail: "The API service is not configured." },
      { status: 500 },
    );
  }

  let upstreamUrl: URL;
  try {
    upstreamUrl = new URL(path, `${apiBaseUrl.replace(/\/+$/, "")}/`);
  } catch {
    return Response.json(
      { detail: "API_BASE_URL must be a valid absolute URL." },
      { status: 500 },
    );
  }
  if (upstreamUrl.protocol !== "http:" && upstreamUrl.protocol !== "https:") {
    return Response.json(
      { detail: "API_BASE_URL must use HTTP or HTTPS." },
      { status: 500 },
    );
  }

  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) {
    headers.set("content-type", contentType);
  }

  const body = await request.arrayBuffer();
  try {
    const upstream = await fetch(upstreamUrl, {
      method: "POST",
      headers,
      body,
      signal: request.signal,
      cache: "no-store",
    });
    const responseHeaders = new Headers();
    for (const name of FORWARDED_RESPONSE_HEADERS) {
      const value = upstream.headers.get(name);
      if (value) {
        responseHeaders.set(name, value);
      }
    }

    return new Response(
      upstream.status === 204 ? null : upstream.body,
      {
        status: upstream.status,
        statusText: upstream.statusText,
        headers: responseHeaders,
      },
    );
  } catch (error) {
    console.error(`Request to the Python API failed at ${upstreamUrl.pathname}.`, error);
    return Response.json(
      { detail: "The Python API service is unavailable." },
      { status: 502 },
    );
  }
}
