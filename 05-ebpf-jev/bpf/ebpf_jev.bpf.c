#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_endian.h>
#include "ebpf_jev_common.h"

#define MAP(name, kind, K, V, size) struct { __uint(type, kind); __uint(max_entries, size); __type(key, K); __type(value, V); } name SEC(".maps")
MAP(models_map, BPF_MAP_TYPE_ARRAY, int, struct jev_model_weights, 2);
MAP(scratch_map, BPF_MAP_TYPE_PERCPU_ARRAY, int, struct jev_scratch, 1);
MAP(protected_objects_map, BPF_MAP_TYPE_HASH, struct object_key, __u8, 256);
MAP(binary_classes, BPF_MAP_TYPE_HASH, struct object_key, __u8, 256);
MAP(monitored_cgroups_map, BPF_MAP_TYPE_HASH, __u64, __u8, 64);
MAP(allowlist_dst_map, BPF_MAP_TYPE_HASH, struct dst_key, __u8, 256);
MAP(tree_map, BPF_MAP_TYPE_ARRAY, int, struct jev_oblivious_gbdt, 1);
MAP(tree_heads, BPF_MAP_TYPE_ARRAY, int, struct jev_tree_heads, 1);
struct { __uint(type, BPF_MAP_TYPE_TASK_STORAGE); __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key,int); __type(value, struct jev_task_state); } task_state_map SEC(".maps");
struct { __uint(type,BPF_MAP_TYPE_RINGBUF); __uint(max_entries,1<<22); } events_rb SEC(".maps");
volatile __u32 active_slot, mode, readers, instrument_noop, stream_details;
__u64 dropped;

static __always_inline bool monitored(void) {
    __u64 cg = bpf_get_current_cgroup_id();
    return bpf_map_lookup_elem(&monitored_cgroups_map, &cg) != 0;
}
static __always_inline struct jev_task_state *state(struct task_struct *t) {
    return bpf_task_storage_get(&task_state_map,t,0,BPF_LOCAL_STORAGE_GET_F_CREATE);
}

SEC("lsm/task_alloc")
int BPF_PROG(jev_fork, struct task_struct *child, unsigned long flags, int ret) {
    __u64 start=bpf_ktime_get_ns();
    if (ret || !mode || !monitored()) return ret;
    struct jev_task_state *parent = state(bpf_get_current_task_btf());
    struct jev_task_state *next = state(child);
    if (!next || !parent) return -1;
    *next = *parent;
    next->fork_depth = parent->fork_depth < 6 ? parent->fork_depth+1 : 6;
    next->inherited_taint = parent->protected_open_count ? 127 : 0;
    next->cgroup_monitored = 1;
    if (stream_details) next->fork_hook_ns=bpf_ktime_get_ns()-start;
    // Hidden state is generation-checked on first use, including after fork.
    return 0;
}
static __always_inline void details(struct jev_ring_event *e, struct jev_task_state *st) {
    e->opens=st->protected_open_count;
    e->execs=st->exec_count_since_protected;
    e->depth=st->fork_depth;
    __builtin_memcpy(e->h,st->h,sizeof(e->h));
}

// At task_alloc the child has no PID yet. Publish its saved hook duration
// and inherited state here, after PID assignment and before the child runs.
SEC("tp_btf/sched_process_fork")
int BPF_PROG(jev_fork_record, struct task_struct *parent, struct task_struct *child) {
    if (!stream_details || !monitored()) return 0;
    struct jev_task_state *st=bpf_task_storage_get(&task_state_map,child,0,0);
    if (!st || !st->fork_hook_ns) return 0;
    struct jev_ring_event *e=bpf_ringbuf_reserve(&events_rb,sizeof(*e),0);
    if (!e) { __sync_fetch_and_add(&dropped,1); return 0; }
    __builtin_memset(e,0,sizeof(*e));
    e->pid=BPF_CORE_READ(child,pid);
    e->ppid=BPF_CORE_READ(parent,tgid);
    e->model_gen=st->model_gen;
    e->event_type=128;
    e->hook_ns=st->fork_hook_ns;
    e->inherited_taint=st->inherited_taint;
    bpf_get_current_comm(e->comm,sizeof(e->comm));
    details(e,st);
    bpf_ringbuf_submit(e,0);
    return 0;
}
static long gram(__u32 i,void *c) {return jev_gram(i,c);}
static long hidden(__u32 i,void *c) {return jev_hidden(i,c);}
static long head(__u32 i,void *c) {return jev_head(i,c);}

struct tree_ctx { struct jev_scratch *s; struct jev_oblivious_gbdt *t; struct jev_tree_heads *aux; int sum[4]; };
static long tree_eval(__u32 i,void *opaque) {
    struct tree_ctx *c=opaque;
    if (i>=32 || i>=c->t->ntrees) return 1;
    int leaf=0;
#pragma unroll
    for (int d=0;d<4;d++) {
        int k=c->t->feature[i][d]&31;
        leaf |= (c->s->in[k] > c->t->threshold[i][d]) << d;
    }
    c->sum[0] += c->t->leaves[i][leaf&15];
#pragma unroll
    for (int k=0;k<3;k++) c->sum[k+1] += c->aux->leaves[i][leaf&15][k];
    return 0;
}

static __always_inline void emit(__u64 start, __u8 type, struct jev_scratch *s,
                                 __u32 gen, __u8 action, struct jev_task_state *st, __u16 port) {
    struct jev_ring_event *e=bpf_ringbuf_reserve(&events_rb,sizeof(*e),0);
    if (!e) { __sync_fetch_and_add(&dropped,1); return; }
    __builtin_memset(e,0,sizeof(*e));
    e->pid=bpf_get_current_pid_tgid()>>32;
    e->ppid=BPF_CORE_READ(bpf_get_current_task_btf(),real_parent,tgid);
    bpf_get_current_comm(e->comm,sizeof(e->comm));
    e->event_type=type;
    if (s) __builtin_memcpy(e->scores,s->scores,4);
    e->action=action; e->inherited_taint=st ? st->inherited_taint : 0; e->model_gen=gen;
    if (stream_details && st) {
        details(e,st);
        if (s) {
            __builtin_memcpy(e->name,s->name,sizeof(e->name));
            bpf_probe_read_kernel(e->x,sizeof(e->x),s->in);
        }
        e->port=port;
    }
    e->hook_ns=bpf_ktime_get_ns()-start;
    bpf_ringbuf_submit(e,0);
}
static __always_inline struct object_key object(struct file *f) {
    struct inode *ino=BPF_CORE_READ(f,f_inode);
    return (struct object_key){BPF_CORE_READ(ino,i_sb,s_dev),BPF_CORE_READ(ino,i_ino)};
}
static __always_inline int destination(struct sockaddr *addr, int len, __s8 *x, __u16 *port) {
    struct dst_key k={};
    k.family=BPF_CORE_READ(addr,sa_family);
    if (k.family==2 && len>=16) {
        struct sockaddr_in *a=(void *)addr;
        k.port=bpf_ntohs(BPF_CORE_READ(a,sin_port));
        bpf_core_read(k.addr,4,&a->sin_addr);
    } else if (k.family==10 && len>=28) {
        struct sockaddr_in6 *a=(void *)addr;
        k.port=bpf_ntohs(BPF_CORE_READ(a,sin6_port));
        bpf_core_read(k.addr,16,&a->sin6_addr);
    } else return 0;
    *port=k.port;
    bool approved=bpf_map_lookup_elem(&allowlist_dst_map,&k)!=0;
    bool local=k.family==2 ? (k.addr[0]==10 || (k.addr[0]==192 && k.addr[1]==168) ||
                (k.addr[0]==172 && (k.addr[1]&240)==16)) : ((k.addr[0]&254)==252);
    x[5]=approved && !local ? 30 : local ? 75 : 127;
    x[6]=k.port==80 || k.port==443 ? 30 : k.port==53 || k.port==22 ? 65 :
         k.port>=32768 ? 95 : 127;
    x[11]=approved && (x[3]==30 || x[3]==65) ? 127 : 0;
    return approved ? 1 : 2;
}
static __always_inline int score(__u64 start, __u8 type, struct file *f,
                                 const char *name, struct sockaddr *addr, int addrlen) {
    if (!monitored()) return 0;
    __u32 m=mode;
    if (!m) {emit(start,type,0,0,ALLOW,0,0);return 0;}
    int zero=0;
    struct jev_task_state *st=state(bpf_get_current_task_btf());
    struct jev_scratch *s=bpf_map_lookup_elem(&scratch_map,&zero);
    if (!st || !s) return -1;
    __builtin_memset(s,0,sizeof(*s));
    st->cgroup_monitored=1;
    s->in[0]=type;
    if (type!=127) {
        struct object_key k=object(f);
        if (type==64) {
            __u8 *cl=bpf_map_lookup_elem(&protected_objects_map,&k);
            // The training vocabulary contains policy-registered file classes.
            // Other opens must not advance the recurrent clock.
            if (!cl) return 0;
            int flags=BPF_CORE_READ(f,f_flags)&3;
            s->in[1]=*cl;
            s->in[2]=flags==0 ? 40 : flags==1 ? 85 : 127;
            if (s->in[1]>=85) {
                if (st->protected_open_count<0xffffffff) st->protected_open_count++;
                st->last_protected_ns=start;
                st->exec_count_since_protected=0;
            }
            name=(void *)BPF_CORE_READ(f,f_path.dentry,d_name.name);
        } else {
            __u8 *cl=bpf_map_lookup_elem(&binary_classes,&k);
            st->binary_class=cl ? *cl : 0;
            if (st->protected_open_count && st->exec_count_since_protected<0xffffffff)
                st->exec_count_since_protected++;
        }
        bpf_probe_read_kernel_str(s->name,sizeof(s->name),name);
    }
    s->in[3]=st->binary_class;
    __u16 port=0;
    int dst=type==127 ? destination(addr,addrlen,s->in,&port) : 0;
    s->in[4]=st->fork_depth>=6 ? 127 : st->fork_depth*25;
    __u64 age=start-st->last_protected_ns;
    s->in[7]=!st->last_protected_ns ? 0 : age<1000000000ULL ? 127 :
             age<=5000000000ULL ? 90 : age<=30000000000ULL ? 50 : 20;
    s->in[8]=st->protected_open_count>=4 ? 127 : st->protected_open_count*32;
    s->in[9]=st->exec_count_since_protected>=4 ? 127 : st->exec_count_since_protected*32;
    s->in[10]=st->inherited_taint;
    bool floor=dst==2 && st->protected_open_count;
    int action=ALLOW;
    __u32 gen=0;
    if (m==1) {
        s->scores[0]=floor ? 255 : 0;
        s->scores[1]=floor && st->inherited_taint && st->exec_count_since_protected ? 255 : 0;
        s->scores[2]=floor ? 0 : 255;
        action=floor ? DENY : ALLOW;
    } else {
        __sync_fetch_and_add(&readers,1);
        int lookup_key=active_slot&1;
        struct jev_model_weights *weights=bpf_map_lookup_elem(&models_map,&lookup_key);
        if (!weights) {__sync_fetch_and_sub(&readers,1);return -1;}
        gen=weights->model_gen;
        struct jev_math c={s,weights};
        if (type!=127) {
            bpf_loop(62,gram,&c,0);
#pragma unroll
            for (int j=0;j<16;j++)
                s->in[16+j]=clamp_byte(s->sums[j]>>(weights->emb_shift&31));
        }
        if (m==2) {
            struct jev_oblivious_gbdt *t=bpf_map_lookup_elem(&tree_map,&zero);
            struct jev_tree_heads *aux=bpf_map_lookup_elem(&tree_heads,&zero);
            if (t && aux) {
                struct tree_ctx ctree={.s=s,.t=t,.aux=aux};
                bpf_loop(32,tree_eval,&ctree,0);
                #pragma unroll
                for (int k=0;k<4;k++) s->scores[k]=weights->sigmoid_lut[(clamp_byte(ctree.sum[k])+128)&255];
            }
        } else {
            if (m==4 && st->model_gen==gen)
                __builtin_memcpy(s->in+32,st->h,32);
            bpf_loop(64,hidden,&c,0);
            bpf_loop(4,head,&c,0);
            if (m==4) __builtin_memcpy(st->h,s->hidden,32);
            st->model_gen=gen;
        }
        if (dst && (floor || (s->scores[0]>=weights->thresh_deny &&
                              s->scores[3]<=weights->max_uncertainty)))
            action=floor && s->scores[3]>weights->max_uncertainty ? ABSTAIN_DENY : DENY;
        __sync_fetch_and_sub(&readers,1);
    }
    // bprm->filename remains the requested script across shebang handling.
    // Display the resolved executable for each pass after scoring that filename.
    if (stream_details && type==0) {
        const char *exe=(void *)BPF_CORE_READ(f,f_path.dentry,d_name.name);
        bpf_probe_read_kernel_str(s->name,sizeof(s->name),exe);
    }
    emit(start,type,s,gen,action,st,port);
    return action!=ALLOW ? -1 : 0;
}

SEC("lsm/file_open")
int BPF_PROG(jev_open,struct file *f,int ret) {
    if (!mode && !instrument_noop) return ret;
    return ret ? ret : score(bpf_ktime_get_ns(),64,f,0,0,0);
}
SEC("lsm/bprm_check_security")
int BPF_PROG(jev_exec,struct linux_binprm *b,int ret) {
    if (ret || (!mode && !instrument_noop)) return ret;
    __u64 start=bpf_ktime_get_ns();
    return score(start,0,BPF_CORE_READ(b,file),BPF_CORE_READ(b,filename),0,0);
}
SEC("lsm/socket_connect")
int BPF_PROG(jev_connect,struct socket *sock,struct sockaddr *addr,int len,int ret) {
    if (!mode && !instrument_noop) return ret;
    return ret ? ret : score(bpf_ktime_get_ns(),127,0,0,addr,len);
}
char LICENSE[] SEC("license")="GPL";
