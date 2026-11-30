evaluation_queries = [
    {
        "query": "Why does my Kubernetes pod keep restarting?",
        "expected_topic": "CrashLoopBackOff",
        "category": "supported"
    },
    {
        "query": "Why can't Kubernetes download my image?",
        "expected_topic": "ImagePullBackOff",
        "category": "supported"
    },
    {
        "query": "Why is my pod stuck waiting for a node?",
        "expected_topic": "Pending Pods",
        "category": "supported"
    },
    {
        "query": "What causes containers to repeatedly crash?",
        "expected_topic": "CrashLoopBackOff",
        "category": "supported"
    },
    {
        "query": "Why is my container image pull failing?",
        "expected_topic": "ImagePullBackOff",
        "category": "supported"
    },
    {
        "query": "What should I check when a container exits unexpectedly?",
        "expected_topic": "CrashLoopBackOff",
        "category": "supported"
    },
    {
        "query": "How can I inspect the logs of a crashing Kubernetes pod?",
        "expected_topic": "CrashLoopBackOff",
        "category": "supported"
    },
    {
        "query": "What are common reasons for an ImagePullBackOff error?",
        "expected_topic": "ImagePullBackOff",
        "category": "supported"
    },
    {
        "query": "How do I troubleshoot a pod that cannot be scheduled?",
        "expected_topic": "Pending Pods",
        "category": "supported"
    },
    {
        "query": "How can I check why a pod is waiting for resources?",
        "expected_topic": "Pending Pods",
        "category": "supported"
    },
    {
        "query": "How can I identify the exact line of code causing my application to crash?",
        "expected_topic": "CrashLoopBackOff",
        "category": "partially_supported"
    },
    {
        "query": "How do I fix a memory leak causing my Kubernetes container to restart?",
        "expected_topic": "OOMKilled",
        "category": "partially_supported"
    },
    {
        "query": "How can I configure Kubernetes image pull secrets for a private registry?",
        "expected_topic": "ImagePullBackOff",
        "category": "partially_supported"
    },
    {
        "query": "How do I increase CPU and memory resources for a pod stuck in Pending state?",
        "expected_topic": "Pending Pods",
        "category": "partially_supported"
    },
    {
        "query": "How can I troubleshoot a Pending pod caused by an unbound persistent volume claim?",
        "expected_topic": "Pending Pods",
        "category": "partially_supported"
    },
    {
        "query": "How do I configure Istio service mesh traffic routing?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How can I configure Horizontal Pod Autoscaler for my application?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How do I deploy an application using Helm charts?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How can I configure Kubernetes network policies?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How do I set up Prometheus and Grafana monitoring for Kubernetes?",
        "expected_topic": None,
        "category": "unsupported"
    },

    # Additional supported queries
    {
        "query": "Which Kubernetes commands can help investigate a pod in CrashLoopBackOff?",
        "expected_topic": "CrashLoopBackOff",
        "category": "supported"
    },
    {
        "query": "What does Kubernetes mean when a pod reports ImagePullBackOff?",
        "expected_topic": "ImagePullBackOff",
        "category": "supported"
    },
    {
        "query": "What are common reasons the scheduler cannot place a pod on a node?",
        "expected_topic": "Pending Pods",
        "category": "supported"
    },
    {
        "query": "How can I investigate a Kubernetes pod that remains in Pending status?",
        "expected_topic": "Pending Pods",
        "category": "supported"
    },

    # Additional partially supported queries
    {
        "query": "How can I investigate a container that is being terminated because of an out-of-memory error?",
        "expected_topic": "OOMKilled",
        "category": "supported"
    },
    {
        "query": "How can I verify whether credentials for a private container registry are causing image pull failures?",
        "expected_topic": "ImagePullBackOff",
        "category": "partially_supported"
    },
    {
        "query": "How do I resolve a pod that is Pending because a node does not have enough allocatable CPU?",
        "expected_topic": "Pending Pods",
        "category": "partially_supported"
    },

    # Additional unsupported queries
    {
        "query": "How do I configure an Ingress controller to expose services outside my Kubernetes cluster?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How can I install and configure cert-manager to manage TLS certificates in Kubernetes?",
        "expected_topic": None,
        "category": "unsupported"
    },
    {
        "query": "How do I troubleshoot Kubernetes RBAC permissions for a service account?",
        "expected_topic": None,
        "category": "unsupported"
    },
]

if __name__ == "__main__":
    print("Total evaluation queries:", len(evaluation_queries))

    for item in evaluation_queries:
        print(item["query"], "->", item["expected_topic"])