__version__ = "0.1.0"

# Trust the OS certificate store: behind a TLS-inspecting corporate proxy the proxy's root CA
# is only there, not in certifi's bundle (-> CERTIFICATE_VERIFY_FAILED on the STAC/CDSE hosts).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
