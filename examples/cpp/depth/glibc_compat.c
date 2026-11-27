/* glibc before 2.32 has no thread-count flag. Zero selects the SDK's
 * thread-safe reference counting path for the lifetime of the process. */
char __libc_single_threaded = 0;
