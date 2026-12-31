"""Files on servers that a store of Icechunk has chunks in, and when somebody has changed them."""

import asyncio
import datetime
import email.utils
import json

import fsspec
from fsspec.asyn import AsyncFileSystem

# The library for S3 has 10 if nobody says more.
CONNECTIONS = 64


class Dates(AsyncFileSystem):
    """For the path of each file, a text in JSON with its etag and the time of its last change, or null."""

    protocol = "dates"
    cachable = False

    def __init__(self, system, **options):
        super().__init__(**options)
        self.system = system

    def unstrip_protocol(self, name):
        return self.system.unstrip_protocol(name)

    async def _cat_file(self, path, start=None, end=None, **options):
        if self.system.async_impl:
            about = await self.system._info(path)
        else:
            about = await asyncio.to_thread(self.system.info, path)
        dates = (about.get(name) for name in ("LastModified", "last_modified", "Last-Modified", "mtime"))
        # Others than S3 and HTTP have etags of other forms under other names.
        found = {"etag": about.get("ETag") or None, "modified": seconds(next(filter(None, dates), None))}
        return json.dumps(found).encode()[start:end]


def seconds(date):
    """From 1970 to this date, or None if it is in an unknown form."""
    if isinstance(date, str):
        try:
            date = email.utils.parsedate_to_datetime(date)
        except ValueError:
            return None
    if isinstance(date, datetime.datetime):
        # Without a zone, it is in that of the server, and those have UTC.
        return (date if date.tzinfo else date.replace(tzinfo=datetime.UTC)).timestamp()
    return date if isinstance(date, int | float) else None


class Place:
    """A folder in a file system."""

    def __init__(self, system, path):
        self.fs, self.path = system, path


def originals(address, options):
    """The files that an address leads to, and their dates."""
    if address.startswith("s3") and "config_kwargs" not in {**fsspec.config.conf.get("s3", {}), **options}:
        options = {**options, "config_kwargs": {"max_pool_connections": CONNECTIONS}}
    system, path = fsspec.url_to_fs(address, **options)
    return Place(system, path), Place(Dates(system), path)
