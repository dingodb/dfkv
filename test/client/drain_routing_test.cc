// Drain routing (MDS-04): a draining member keeps its ring position and
// serves reads; clients send it no new writes, read it after a miss at a
// key's new owner, and send REMOVE and RETAIN to both. Run over a scripted
// transport of several nodes, both the TCP form (scalar bodies) and the
// pipelined RDMA form (batch bodies), and once against real nodes over TCP
// for the node's kDrain op.
#include "client/dfkv_c_api.h"
#include "client/kv_client.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cache/kv_node_server.h"
#include "client/key_map.h"
#include "common/membership.h"
#include "scripted_topology_mds.h"
#include "transport/transport.h"
#include "transport/wire.h"
#include "utils/con_hash.h"
#include "utils/net_util.h"
#include "utils/wire_limits.h"

using namespace dfkv;  // NOLINT

namespace {

// Several nodes, each a map of values; every request names its node.
class NodesTransport final : public Transport {
 public:
  using Key = std::pair<uint64_t, uint64_t>;
  explicit NodesTransport(bool pipelined) : pipelined_(pipelined) {}

  std::mutex mu;
  std::map<std::string, std::map<Key, std::string>> store;
  std::map<std::string, std::set<Key>> retained;
  std::map<std::string, int> reads;  // reads and exists, by node
  std::string failing_removes;        // a node whose REMOVEs fail
  std::string failing_reads, invalid_reads, unsupported_retain;
  std::map<std::string, Status> custom_read_status;
  std::map<std::string, std::vector<Status>> scripted_read_statuses;
  std::map<std::string, std::string> exist_replies;
  std::map<std::string, int> removed_within_queries;
  std::function<void(const std::string&)> on_range;
  std::map<std::string, int> empty_range_replies;
  std::string bodyless_exist_miss;
  bool truncate_range = false;
  bool truncate_range_lengths = false;
  bool truncate_exist = false;

  static Key K(const BlockKey& key) { return {key.digest_hi, key.digest_lo}; }

  bool pipelined() const override { return pipelined_; }
  Status Cache(const std::string& node, const BlockKey& key, const void* data,
               size_t len) override {
    std::lock_guard<std::mutex> lk(mu);
    store[node][K(key)].assign(static_cast<const char*>(data), len);
    return Status::kOk;
  }
  Status Range(const std::string& node, const BlockKey& key, uint64_t offset,
               uint64_t length, std::string* out,
               uint64_t* value_len) override {
    std::function<void(const std::string&)> hook;
    Status st = Status::kOk;
    {
      std::lock_guard<std::mutex> lk(mu);
      ++reads[node];
      hook = on_range;
      auto scripted = scripted_read_statuses.find(node);
      if (scripted != scripted_read_statuses.end() &&
          !scripted->second.empty()) {
        st = scripted->second.front();
        scripted->second.erase(scripted->second.begin());
        if (st != Status::kOk) {
          hook = nullptr;
          return st;
        }
      }
      const auto custom = custom_read_status.find(node);
      if (custom != custom_read_status.end()) return custom->second;
      if (node == failing_reads) return Status::kIOError;
      if (node == invalid_reads) return Status::kInvalid;
      const auto& values = store[node];
      const auto it = values.find(K(key));
      if (it == values.end()) {
        st = Status::kNotFound;
      } else {
        if (value_len) *value_len = it->second.size();
        if (offset > it->second.size()) return Status::kInvalid;
        *out = it->second.substr(offset, length);
        st = Status::kOk;
      }
    }
    if (hook) hook(node);
    return st;
  }
  std::vector<Status> RangeInto(
      const std::string& node, const std::vector<BlockKey>& keys,
      const std::vector<RangeDst>& dsts,
      std::vector<uint64_t>* value_lens) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      auto empty = empty_range_replies.find(node);
      if (truncate_range ||
          (empty != empty_range_replies.end() && empty->second > 0)) {
        if (!truncate_range) --empty->second;
        ++reads[node];
        if (value_lens) value_lens->clear();
        return {};
      }
      if (truncate_range_lengths) {
        ++reads[node];
        if (value_lens) value_lens->clear();
        return std::vector<Status>(keys.size(), Status::kOk);
      }
    }
    return Transport::RangeInto(node, keys, dsts, value_lens);
  }
  Status Lookup(const std::string& node, const BlockKey& key,
                uint64_t* value_len) override {
    std::lock_guard<std::mutex> lk(mu);
    const auto custom = custom_read_status.find(node);
    if (custom != custom_read_status.end()) return custom->second;
    if (node == failing_reads) return Status::kIOError;
    if (node == invalid_reads) return Status::kInvalid;
    const auto& values = store[node];
    const auto it = values.find(K(key));
    if (it == values.end()) return Status::kNotFound;
    *value_len = it->second.size();
    return Status::kOk;
  }
  Status Exist(const std::string& node, const BlockKey& key,
               bool* exist) override {
    std::lock_guard<std::mutex> lk(mu);
    ++reads[node];
    const auto custom = custom_read_status.find(node);
    if (custom != custom_read_status.end()) return custom->second;
    if (node == failing_reads) return Status::kIOError;
    if (node == invalid_reads) return Status::kInvalid;
    *exist = store[node].count(K(key)) != 0;
    return Status::kOk;
  }
  Status ExistBatch(const std::string& node, uint64_t, uint64_t count,
                    const std::string&, std::string* out) override {
    std::lock_guard<std::mutex> lk(mu);
    if (node == bodyless_exist_miss) {
      reads[node] += static_cast<int>(count);
      out->clear();
      return Status::kNotFound;
    }
    const auto it = exist_replies.find(node);
    if (it == exist_replies.end()) return Status::kInvalid;
    reads[node] += static_cast<int>(count);
    *out = it->second;
    return Status::kOk;
  }
  std::vector<Status> ExistMany(const std::string& node,
                                const std::vector<BlockKey>& keys,
                                std::vector<char>* exists,
                                std::string* out_dev = nullptr) override {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (truncate_exist) {
        ++reads[node];
        if (exists) exists->clear();
        return std::vector<Status>(keys.size(), Status::kOk);
      }
    }
    return Transport::ExistMany(node, keys, exists, out_dev);
  }
  Status RemovedWithin(const std::string& node, uint64_t, uint64_t count,
                       const std::string&, std::string* out) override {
    std::lock_guard<std::mutex> lk(mu);
    ++removed_within_queries[node];
    out->assign(4 + count, '\0');
    net::PutU32(&(*out)[0], 3600000);
    return Status::kOk;
  }
  Status Remove(const std::string& node, const BlockKey& key) override {
    std::lock_guard<std::mutex> lk(mu);
    if (node == failing_removes) return Status::kIOError;
    return store[node].erase(K(key)) ? Status::kOk : Status::kNotFound;
  }
  Status Retain(const std::string& node, uint64_t, uint64_t count,
                const std::string& payload, std::string* out) override {
    std::lock_guard<std::mutex> lk(mu);
    if (node == unsupported_retain) return Status::kInvalid;
    out->assign(count, static_cast<char>(KVClient::kRetMiss));
    for (uint64_t i = 0; i < count; ++i) {
      const char* k = payload.data() + kRetainHeaderBytes + i * kRetainKeyBytes;
      const Key key{net::GetU64(k), net::GetU64(k + 8)};
      retained[node].insert(key);
      if (store[node].count(key))
        (*out)[i] = static_cast<char>(KVClient::kRetProtectedNew);
    }
    out->resize(count + kRetainTrailerBytes);
    RetainTrailer t;
    t.max_ttl_s = 3600;
    t.headroom_pct = 100;
    EncodeRetainTrailer(&(*out)[count], t);
    return Status::kOk;
  }

 private:
  const bool pipelined_;
};

const std::string kNs = "drain/test";
const std::vector<std::string> kIds = {"a", "b", "c"};
std::string Addr(const std::string& id) {
  return "127.0.0.1:" + std::to_string(1 + (id[0] - 'a'));
}
std::vector<MemberInfo> View(const std::set<std::string>& draining) {
  std::vector<MemberInfo> ms;
  for (size_t i = 0; i < kIds.size(); ++i) {
    MemberInfo m{kIds[i], "127.0.0.1", static_cast<uint32_t>(1 + i), 1};
    m.draining = draining.count(kIds[i]) != 0;
    ms.push_back(m);
  }
  return ms;
}
std::vector<std::pair<std::string, std::string>> Pairs() {
  std::vector<std::pair<std::string, std::string>> p;
  for (const auto& id : kIds) p.push_back({id, Addr(id)});
  return p;
}
// The owner of a key on the ring of `ids`, as KVClient builds it.
std::string Owner(const std::string& key, const std::vector<std::string>& ids) {
  ConHash ring;
  for (const auto& id : ids) ring.AddNode(id, 1);
  ring.Build();
  std::string name;
  ring.LookupHash(ConHash::KeyHash(key), &name);
  return name;
}
// Keys whose full-ring owner is `id`.
std::vector<std::string> KeysOwnedBy(const std::string& id, size_t n,
                                     const std::string& prefix) {
  std::vector<std::string> keys;
  for (int i = 0; keys.size() < n; ++i) {
    const std::string key = prefix + std::to_string(i);
    if (Owner(key, kIds) == id) keys.push_back(key);
  }
  return keys;
}
NodesTransport::Key K(const std::string& key) {
  return NodesTransport::K(ToBlockKey(kNs, key));
}
std::string Metric(KVClient& c, const std::string& op,
                   const std::string& result) {
  const std::string text = c.MetricsSnapshot();
  const std::string line = "dfkv_client_drain_requests_total{op=\"" + op +
                           "\",result=\"" + result + "\"} ";
  const size_t at = text.find(line);
  if (at == std::string::npos) return "absent";
  return text.substr(at + line.size(), text.find('\n', at) - at - line.size());
}

class DrainRouting : public ::testing::TestWithParam<bool> {
 protected:
  DrainRouting()
      : t(GetParam()),
        old_client(Pairs(), kNs, &t),
        client(Pairs(), kNs, &t) {
    client.SetMembers(View({"b"}));  // b drains; old_client does not know
  }
  NodesTransport t;
  KVClient old_client;  // a client that predates drain: one ring, a b c
  KVClient client;
};

INSTANTIATE_TEST_SUITE_P(TcpAndPipelined, DrainRouting, ::testing::Bool());

TEST_P(DrainRouting, WritesAvoidTheDrainerAndReadsFindWhatItHolds) {
  const std::string v(32, 'v');
  const auto on_b = KeysOwnedBy("b", 8, "held-");
  for (const auto& key : on_b)
    ASSERT_TRUE(old_client.Put(key, v.data(), v.size()));
  ASSERT_EQ(t.store[Addr("b")].size(), on_b.size());

  // Every read form finds the drainer's keys after a miss at the new owner.
  std::string out(v.size(), '\0');
  EXPECT_TRUE(client.Get(on_b[0], &out[0], out.size()));
  EXPECT_EQ(out, v);
  std::string auto_out;
  EXPECT_TRUE(client.GetAuto(on_b[1], &auto_out));
  EXPECT_EQ(auto_out, v);
  EXPECT_TRUE(client.Exist(on_b[2]));
  std::vector<std::string> outs(on_b.size(), std::string(v.size(), '\0'));
  std::vector<KvGetItem> items;
  for (size_t i = 0; i < on_b.size(); ++i)
    items.push_back({on_b[i], &outs[i][0], outs[i].size()});
  std::vector<ItemStatus> status;
  const auto got = client.BatchGet(items, &status);
  for (size_t i = 0; i < on_b.size(); ++i) {
    EXPECT_TRUE(got[i]) << on_b[i];
    EXPECT_EQ(status[i], ItemStatus::kOk);
    EXPECT_EQ(outs[i], v);
  }
  std::vector<size_t> lens;
  const auto got_auto = client.BatchGetAuto(items, &lens);
  for (size_t i = 0; i < on_b.size(); ++i) {
    EXPECT_TRUE(got_auto[i]);
    EXPECT_EQ(lens[i], v.size());
  }
  const auto exist = client.BatchExist(on_b);
  for (size_t i = 0; i < on_b.size(); ++i) EXPECT_TRUE(exist[i]);
  std::vector<KvGetItemSg> sg;
  for (size_t i = 0; i < on_b.size(); ++i)
    sg.push_back({on_b[i], {&outs[i][0]}, {outs[i].size()}});
  std::vector<size_t> sg_lens;
  const auto got_sg = client.BatchGetAutoSg(sg, &sg_lens);
  for (size_t i = 0; i < on_b.size(); ++i) {
    EXPECT_TRUE(got_sg[i]);
    EXPECT_EQ(sg_lens[i], v.size());
  }
  EXPECT_NE(Metric(client, "read", "served"), "0");
  EXPECT_NE(Metric(client, "read", "served"), "absent");

  // New writes of b's keys go to their owner on the ring without b.
  const auto fresh = KeysOwnedBy("b", 8, "fresh-");
  for (const auto& key : fresh) {
    ASSERT_TRUE(client.Put(key, v.data(), v.size()));
    const std::string owner = Owner(key, {"a", "c"});
    EXPECT_EQ(t.store[Addr(owner)].count(K(key)), 1u) << key;
  }
  std::vector<KvPutItem> puts;
  const auto batch_fresh = KeysOwnedBy("b", 8, "batch-fresh-");
  for (const auto& key : batch_fresh) puts.push_back({key, v.data(), v.size()});
  for (bool ok : client.BatchPut(puts)) EXPECT_TRUE(ok);
  EXPECT_EQ(t.store[Addr("b")].size(), on_b.size()) << "b took a new write";
}

TEST_P(DrainRouting, AMissOfAKeyTheDrainerDoesNotOwnDoesNotAskIt) {
  const auto on_a = KeysOwnedBy("a", 8, "elsewhere-");
  std::string out(8, '\0');
  for (const auto& key : on_a) EXPECT_FALSE(client.Get(key, &out[0], out.size()));
  EXPECT_FALSE(client.BatchExist(on_a)[0]);
  EXPECT_EQ(t.reads[Addr("b")], 0);
  // A miss of b's own key asks b once.
  const auto on_b = KeysOwnedBy("b", 1, "absent-");
  EXPECT_FALSE(client.Get(on_b[0], &out[0], out.size()));
  EXPECT_EQ(t.reads[Addr("b")], 1);
  EXPECT_EQ(Metric(client, "read", "not_served"), "1");
}

// A key written before the drain (on b) and again during it (on its new
// owner): a REMOVE must take both, or a read would find b's copy.
TEST_P(DrainRouting, RemoveTakesTheKeyFromBothOwners) {
  const std::string old_value(16, 'o'), new_value(16, 'n');
  const auto keys = KeysOwnedBy("b", 6, "removed-");
  for (const auto& key : keys) {
    ASSERT_TRUE(old_client.Put(key, old_value.data(), old_value.size()));
    ASSERT_TRUE(client.Put(key, new_value.data(), new_value.size()));
  }
  EXPECT_TRUE(client.Remove(keys[0]));
  std::vector<std::string> rest(keys.begin() + 1, keys.end());
  for (bool ok : client.BatchRemove(rest)) EXPECT_TRUE(ok);
  std::string out(16, '\0');
  for (const auto& key : keys) {
    EXPECT_FALSE(client.Get(key, &out[0], out.size())) << key;
    EXPECT_EQ(t.store[Addr("b")].count(K(key)), 0u);
    EXPECT_EQ(t.store[Addr(Owner(key, {"a", "c"}))].count(K(key)), 0u);
  }
  EXPECT_EQ(Metric(client, "remove", "served"), std::to_string(keys.size()));
}

TEST_P(DrainRouting, ARemoveTheDrainerDidNotConfirmFails) {
  const std::string v(16, 'v');
  const auto keys = KeysOwnedBy("b", 2, "stuck-");
  for (const auto& key : keys) ASSERT_TRUE(old_client.Put(key, v.data(), v.size()));
  t.failing_removes = Addr("b");
  EXPECT_FALSE(client.Remove(keys[0]));
  EXPECT_FALSE(client.BatchRemove({keys[1]})[0]);
  EXPECT_EQ(Metric(client, "remove", "not_served"), "2");
}

// RETAIN goes to both owners, and a key only the drainer holds is answered
// with the drainer's code.
TEST_P(DrainRouting, RetainProtectsTheDrainersCopyToo) {
  const std::string v(16, 'v');
  const auto keys = KeysOwnedBy("b", 4, "kept-");
  ASSERT_TRUE(old_client.Put(keys[0], v.data(), v.size()));  // only on b
  ASSERT_TRUE(client.Put(keys[1], v.data(), v.size()));      // only on the new owner
  std::vector<uint8_t> out(keys.size(), 0);
  KVClient::RetainRequest req;
  req.ttl_s = 60;
  req.mode = kRetainModeSet;
  client.BatchRetain(keys, req, out.data());
  EXPECT_EQ(out[0], KVClient::kRetProtectedNew) << "only b holds it";
  EXPECT_EQ(out[1], KVClient::kRetProtectedNew) << "the new owner holds it";
  EXPECT_EQ(out[2], KVClient::kRetMiss);
  for (const auto& key : keys) {
    EXPECT_EQ(t.retained[Addr("b")].count(K(key)), 1u) << key;
    EXPECT_EQ(t.retained[Addr(Owner(key, {"a", "c"}))].count(K(key)), 1u) << key;
  }
  EXPECT_EQ(Metric(client, "retain", "served"), "1");
  EXPECT_EQ(Metric(client, "retain", "not_served"), "3");
}

// Mixed versions, a known limit: a client that predates drain still routes
// b's keys to b. Its REMOVE of a key a new client wrote during the drain
// reaches only b, so the new owner's copy stays readable until it is evicted
// or removed by a new client. docs/DEPLOY.md says to upgrade every client
// that REMOVEs before draining.
TEST_P(DrainRouting, AnOldClientsRemoveDoesNotReachTheNewOwner) {
  const std::string v(16, 'v');
  const std::string key = KeysOwnedBy("b", 1, "mixed-")[0];
  ASSERT_TRUE(client.Put(key, v.data(), v.size()));
  EXPECT_TRUE(old_client.Remove(key));  // kNotFound on b counts as removed
  std::string out(16, '\0');
  EXPECT_TRUE(client.Get(key, &out[0], out.size()))
      << "the documented limit no longer holds: update docs/DEPLOY.md";
  // A new client's REMOVE does reach both.
  EXPECT_TRUE(client.Remove(key));
  EXPECT_FALSE(client.Get(key, &out[0], out.size()));
  // The other way round needs no help: an old client's PUT lands on b,
  // where a new client's read finds it after the miss.
  ASSERT_TRUE(old_client.Put(key, v.data(), v.size()));
  EXPECT_TRUE(client.Get(key, &out[0], out.size()));
}

TEST_P(DrainRouting, WithEveryMemberDrainingWritesGoWhereTheyAlwaysWent) {
  client.SetMembers(View({"a", "b", "c"}));
  const std::string v(16, 'v');
  for (const auto& key : KeysOwnedBy("b", 4, "all-")) {
    ASSERT_TRUE(client.Put(key, v.data(), v.size()));
    EXPECT_EQ(t.store[Addr("b")].count(K(key)), 1u);
  }
  EXPECT_NE(client.MetricsSnapshot().find("dfkv_client_ring_draining_members 0"),
            std::string::npos);
}

TEST_P(DrainRouting, AnUndrainedMemberTakesWritesAgain) {
  client.SetMembers(View({}));
  const std::string v(16, 'v');
  for (const auto& key : KeysOwnedBy("b", 4, "back-")) {
    ASSERT_TRUE(client.Put(key, v.data(), v.size()));
    EXPECT_EQ(t.store[Addr("b")].count(K(key)), 1u);
  }
  EXPECT_EQ(Metric(client, "read", "served"), "0");
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : name_(name) {
    ::setenv(name, value.c_str(), 1);
  }
  ~ScopedEnv() { ::unsetenv(name_); }

 private:
  const char* name_;
};

TEST_P(DrainRouting, DrainOnlyAfterNotFound) {
  const auto k = KeysOwnedBy("b", 3, "guard-");
  for (const auto& key : k) ASSERT_TRUE(old_client.Put(key, "old!", 4));
  ASSERT_TRUE(client.Put(k[0], "new", 3));
  ASSERT_TRUE(client.Put(k[1], "new!", 4));
  ASSERT_TRUE(client.Put(k[2], "new!", 4));

  std::string out(4, '?');
  ASSERT_TRUE(client.Get(k[0], out.data(), 3));
  ASSERT_EQ(out.substr(0, 3), "new");
  out.assign(4, '?');
  EXPECT_FALSE(client.Get(k[0], out.data(), 4));

  ASSERT_TRUE(client.Get(k[1], out.data(), 4));
  ASSERT_EQ(out, "new!");
  t.invalid_reads = client.OwnerOf(k[2]);
  const int before_invalid = t.reads[t.invalid_reads];
  EXPECT_FALSE(client.Get(k[2], out.data(), 4));
  EXPECT_EQ(t.reads[t.invalid_reads], before_invalid + 1);
  t.invalid_reads.clear();

  t.failing_reads = client.OwnerOf(k[1]);
  const int before_io = t.reads[t.failing_reads];
  EXPECT_FALSE(client.Get(k[1], out.data(), 4));
  EXPECT_EQ(t.reads[t.failing_reads], before_io + 1);
  t.failing_reads.clear();

  EXPECT_EQ(t.reads[Addr("b")], 0);
  EXPECT_EQ(Metric(client, "read", "served"), "0");
  EXPECT_EQ(Metric(client, "read", "not_served"), "0");
}

TEST_P(DrainRouting, DrainMixedBatch) {
  const auto k = KeysOwnedBy("b", 3, "mixed-errors-");
  for (const auto& key : k) ASSERT_TRUE(old_client.Put(key, "old!", 4));
  ASSERT_TRUE(client.Put(k[0], "new!", 4));  // hit on new owner
  // k[1] is absent on new owner -> legitimate drain fallback to b ("old!")
  ASSERT_TRUE(client.Put(k[2], "new", 3));   // length mismatch on new owner
  for (bool with_status : {false, true}) {
    const int before = t.reads[Addr("b")];
    std::vector<std::string> out(3, std::string(4, '?'));
    std::vector<KvGetItem> items;
    for (size_t i = 0; i < 3; ++i)
      items.push_back({k[i], out[i].data(), 4, {}});
    std::vector<ItemStatus> st;
    EXPECT_EQ(client.BatchGet(items, with_status ? &st : nullptr),
              (std::vector<bool>{true, true, false}));
    EXPECT_EQ(out[0], "new!");
    EXPECT_EQ(out[1], "old!");
    EXPECT_EQ(t.reads[Addr("b")] - before, 1);
    if (with_status) {
      EXPECT_EQ(st, (std::vector<ItemStatus>{ItemStatus::kOk, ItemStatus::kOk,
                                             ItemStatus::kLengthMismatch}));
    }
  }
}

TEST_P(DrainRouting, DrainNoAutoOnOversize) {
  const std::string key = KeysOwnedBy("b", 1, "oversize-")[0];
  ASSERT_TRUE(old_client.Put(key, "old!", 4));
  ASSERT_TRUE(client.Put(key, "newer", 5));

  std::string out(4, '?'), str;
  size_t n = 100;
  EXPECT_FALSE(client.GetAuto(key, &str, 4));
  EXPECT_TRUE(str.empty());
  EXPECT_FALSE(client.GetAuto(key, out.data(), 4, &n));
  EXPECT_EQ(n, 0u);

  for (bool with_status : {false, true}) {
    std::vector<ItemStatus> st;
    std::vector<size_t> lens;
    auto* status = with_status ? &st : nullptr;
    EXPECT_FALSE(
        client.BatchGetAuto({{key, out.data(), 4, {}}}, &lens, status).at(0));
    EXPECT_EQ(lens.at(0), 0u);
    if (status) {
      EXPECT_EQ(st.at(0), ItemStatus::kLengthMismatch);
    }

    EXPECT_FALSE(client
                     .BatchGetAutoSg(
                         {{key, {out.data(), out.data() + 2}, {2, 2}, {}}},
                         &lens, status)
                     .at(0));
    EXPECT_EQ(lens.at(0), 0u);
    if (status) {
      EXPECT_EQ(st.at(0), ItemStatus::kLengthMismatch);
    }
  }
  EXPECT_EQ(t.reads[Addr("b")], 0);
  EXPECT_EQ(Metric(client, "read", "served"), "0");
}

TEST_P(DrainRouting, DrainNoAnchoredFallbackOnErrorAndCooling) {
  const std::string anchor = KeysOwnedBy("b", 1, "anchor-")[0];
  const std::string key = KeysOwnedBy("a", 1, "object-")[0];
  ASSERT_TRUE(old_client.BatchPut({{key, "old!", 4, anchor}}).at(0));
  ASSERT_TRUE(client.BatchPut({{key, "new!", 4, anchor}}).at(0));

  KVClient reader(Pairs(), kNs, &t);
  reader.SetMembers(View({"b"}));
  t.failing_reads = reader.OwnerOf(anchor);

  std::string out(4, '?');
  const std::vector<KvGetItem> items{{key, out.data(), 4, anchor}};
  std::vector<ItemStatus> st;
  EXPECT_FALSE(reader.BatchGet(items, &st).at(0));
  EXPECT_EQ(st.at(0), ItemStatus::kIOError);
  EXPECT_EQ(t.reads[t.failing_reads], 1);
  EXPECT_FALSE(reader.BatchGet(items, nullptr).at(0));
  EXPECT_FALSE(reader.BatchGet(items, &st).at(0));
  EXPECT_EQ(st.at(0), ItemStatus::kPeerCooling);
  EXPECT_EQ(t.reads[t.failing_reads], 1);
  EXPECT_EQ(t.reads[Addr("b")], 0);
}

TEST_P(DrainRouting, DrainExistRequiresOwnerMiss) {
  const auto key = KeysOwnedBy("b", 1, "probe-err-")[0];
  ASSERT_TRUE(old_client.Put(key, "old!", 4));
  for (bool batch : {false, true}) {
    SCOPED_TRACE(batch);
    KVClient reader(Pairs(), kNs, &t);
    reader.SetMembers(View({"b"}));
    const auto owner = reader.OwnerOf(key);
    const int before = t.reads[owner];
    t.failing_reads = owner;
    auto probe = [&]() -> bool {
      return batch ? bool(reader.BatchExist({key}).at(0)) : reader.Exist(key);
    };
    EXPECT_FALSE(probe());  // I/O error
    EXPECT_EQ(t.reads[owner], before + 1);
    EXPECT_FALSE(probe());  // cooldown
    EXPECT_EQ(t.reads[owner], before + 1);
    EXPECT_EQ(t.reads[Addr("b")], 0);
    t.failing_reads.clear();
  }
  EXPECT_TRUE(client.Exist(key));
  EXPECT_TRUE(client.BatchExist({key}).at(0));
  EXPECT_EQ(t.reads[Addr("b")], 2);
}

TEST_P(DrainRouting, DrainExistBatchPerItem) {
  const auto anchor = KeysOwnedBy("b", 1, "probe-anchor-")[0];
  const std::vector<std::string> keys{"present", "missing", "invalid"};
  const KvRouteKeys routes(keys.size(), anchor);
  const auto owner = client.OwnerOf(anchor);
  t.exist_replies[owner] = {static_cast<char>(Status::kOk),
                            static_cast<char>(Status::kNotFound),
                            static_cast<char>(Status::kInvalid)};
  // The drainer holds both the missing and the rejected key.
  for (size_t i : {1u, 2u})
    ASSERT_TRUE(old_client.BatchPut({{keys[i], "old!", 4, anchor}}).at(0));
  EXPECT_EQ(client.BatchExist(keys, &routes),
            (std::vector<bool>{true, true, false}));
  EXPECT_EQ(t.reads[owner], 3);
  EXPECT_EQ(t.reads[Addr("b")], 1);
}

TEST_P(DrainRouting, DrainRetainSetWithUnsupportedOwner) {
  const auto key = KeysOwnedBy("b", 1, "unsupported-")[0];
  ASSERT_TRUE(old_client.Put(key, "old!", 4));
  t.unsupported_retain = client.OwnerOf(key);
  KVClient::RetainRequest req;
  req.mode = kRetainModeSet;
  req.ttl_s = 60;
  uint8_t result = KVClient::kRetError;
  client.BatchRetain({key}, req, &result);
  ASSERT_EQ(t.retained[Addr("b")].count(K(key)), 1u);
  EXPECT_EQ(result, KVClient::kRetProtectedNew);
  std::string out(4, '?');
  EXPECT_TRUE(client.Get(key, out.data(), 4));
  EXPECT_EQ(out, "old!");
}

TEST_P(DrainRouting, DrainBoundedRetryRecoveryAndTerminalFailure) {
  // Choose 3 steady-hit keys on the non-target write owner, plus 1 target key
  // owned by draining b whose write owner is the other active node.
  const std::string target = KeysOwnedBy("b", 1, "retry-target-")[0];
  const std::string target_owner = client.OwnerOf(target);
  const std::string other_id = (target_owner == Addr("a")) ? "c" : "a";
  const auto steady = KeysOwnedBy(other_id, 3, "retry-steady-");
  ASSERT_TRUE(old_client.Put(target, "old!", 4));
  ASSERT_TRUE(client.Put(target, "new!", 4));
  for (const auto& s : steady) ASSERT_TRUE(client.Put(s, "hit!", 4));

  auto make_batch = [&](std::vector<std::string>* bufs) {
    bufs->assign(4, std::string(4, '?'));
    std::vector<KvGetItem> items;
    for (size_t i = 0; i < 3; ++i)
      items.push_back({steady[i], (*bufs)[i].data(), 4, {}});
    items.push_back({target, (*bufs)[3].data(), 4, {}});
    return items;
  };

  // 1) Transient kIOError on pass 1: pipelined mode retries once (within busy
  // grace) and recovers "new!" without touching b; scalar mode fails without
  // touching b.
  {
    t.scripted_read_statuses[target_owner] = {Status::kIOError, Status::kOk};
    std::vector<std::string> bufs;
    std::vector<ItemStatus> st;
    const auto got = client.BatchGet(make_batch(&bufs), &st);
    if (GetParam()) {
      EXPECT_EQ(got, (std::vector<bool>{true, true, true, true}));
      EXPECT_EQ(bufs[3], "new!");
      EXPECT_EQ(st[3], ItemStatus::kOk);
    } else {
      EXPECT_EQ(got, (std::vector<bool>{true, true, true, false}));
      EXPECT_EQ(st[3], ItemStatus::kIOError);
    }
    EXPECT_EQ(t.reads[Addr("b")], 0);
    t.scripted_read_statuses.clear();
  }

  // 2) Pass 1 returns kNotFound, retry pass 2 hits kIOError: pass 1's
  // kNotFound must NOT be reused to authorize drain fallback on pipelined.
  if (GetParam()) {
    t.scripted_read_statuses[target_owner] = {Status::kNotFound,
                                              Status::kIOError};
    std::vector<std::string> bufs;
    std::vector<ItemStatus> st;
    const auto got = client.BatchGet(make_batch(&bufs), &st);
    EXPECT_EQ(got, (std::vector<bool>{true, true, true, false}));
    EXPECT_EQ(st[3], ItemStatus::kIOError);
    EXPECT_EQ(t.reads[Addr("b")], 0);
    t.scripted_read_statuses.clear();
  }

  // 3) With DFKV_GET_MISS_RETRIES=0, one kIOError fails immediately without
  // touching b on both transports; an authentic kNotFound still falls back.
  {
    ScopedEnv no_retry("DFKV_GET_MISS_RETRIES", "0");
    KVClient no_retry_client(Pairs(), kNs, &t);
    no_retry_client.SetMembers(View({"b"}));
    // Stamp PeerHealth last_good on target_owner so the scripted kIOError stays
    // inside busy grace (proving DFKV_GET_MISS_RETRIES=0 disables the retry
    // pass rather than cooling the peer) and leaves target_owner uncooled for
    // the subsequent authentic-miss check.
    ASSERT_TRUE(no_retry_client.Exist(target));
    t.scripted_read_statuses[target_owner] = {Status::kIOError, Status::kOk};
    std::vector<std::string> bufs;
    std::vector<ItemStatus> st;
    const auto got = no_retry_client.BatchGet(make_batch(&bufs), &st);
    EXPECT_EQ(got, (std::vector<bool>{true, true, true, false}));
    EXPECT_EQ(st[3], ItemStatus::kIOError);
    EXPECT_EQ(t.reads[Addr("b")], 0);
    t.scripted_read_statuses.clear();

    const std::string cold = KeysOwnedBy("b", 1, "retry-cold-")[0];
    ASSERT_TRUE(old_client.Put(cold, "old!", 4));
    std::string out(4, '?');
    EXPECT_EQ(no_retry_client.BatchGet({{cold, out.data(), 4, {}}}, &st),
              std::vector<bool>{true});
    EXPECT_EQ(out, "old!");
    EXPECT_EQ(st[0], ItemStatus::kOk);
    EXPECT_EQ(t.reads[Addr("b")], 1);
  }
}

TEST_P(DrainRouting, RetryBudgetSpansBothDrainers) {
  ScopedEnv retries("DFKV_GET_MISS_RETRIES", "1");
  KVClient reader(Pairs(), kNs, &t);
  reader.SetMembers(View({"a", "b"}));
  auto keys = KeysOwnedBy("a", 3, "multi-a-");
  // An intervening primary hit makes the fallback indices non-contiguous.
  keys.insert(keys.begin() + 1, KeysOwnedBy("c", 1, "multi-c-")[0]);
  keys.push_back(KeysOwnedBy("b", 1, "multi-b-")[0]);
  const std::vector<std::string> expected{
      "aaa1", "live", "aaa2", "aaa3", "bbbb"};
  std::vector<std::string> out(keys.size(), std::string(4, '?'));
  std::vector<KvGetItem> items;
  std::vector<KvGetItemSg> sg;
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_TRUE(old_client.Put(keys[i], expected[i].data(), 4));
    ASSERT_EQ(reader.OwnerOf(keys[i]), Addr("c"));
    items.push_back({keys[i], out[i].data(), 4, {}});
    sg.push_back({keys[i], {out[i].data()}, {4}, {}});
  }
  EXPECT_EQ(reader.BatchExist(keys), std::vector<bool>(keys.size(), true));
  EXPECT_EQ(t.reads[Addr("a")], 3);
  EXPECT_EQ(t.reads[Addr("b")], 1);
  EXPECT_EQ(t.reads[Addr("c")], 5);

  // The lone miss on b qualifies for retry only across the entire fallback.
  for (const std::string mode : {"exact", "auto", "sg"}) {
    SCOPED_TRACE(mode);
    // TCP exact and auto reads fan out directly without a retry pass.
    const bool can_retry = GetParam() || mode == "sg";
    t.reads.clear();
    if (can_retry)
      t.scripted_read_statuses[Addr("b")] = {Status::kNotFound, Status::kOk};
    for (auto& buf : out) std::memset(buf.data(), '?', 4);
    std::vector<ItemStatus> st;
    std::vector<size_t> lens;
    std::vector<bool> hits;
    if (mode == "exact")
      hits = reader.BatchGet(items, &st);
    else if (mode == "auto")
      hits = reader.BatchGetAuto(items, &lens, &st);
    else
      hits = reader.BatchGetAutoSg(sg, &lens, &st);
    EXPECT_EQ(hits, std::vector<bool>(keys.size(), true));
    EXPECT_EQ(st, std::vector<ItemStatus>(keys.size(), ItemStatus::kOk));
    EXPECT_EQ(out, expected);
    if (mode != "exact") {
      EXPECT_EQ(lens, std::vector<size_t>(keys.size(), 4));
    }
    EXPECT_EQ(t.reads[Addr("a")], 3);
    EXPECT_EQ(t.reads[Addr("b")], can_retry ? 2 : 1);
    EXPECT_EQ(t.reads[Addr("c")], 5);
  }
}

TEST(DrainPipelined, MissingStatusRetriesWithoutDrain) {
  ScopedEnv retries("DFKV_GET_MISS_RETRIES", "1");
  NodesTransport t(true);
  KVClient writer(Pairs(), kNs, &t);
  const auto target = KeysOwnedBy("b", 1, "short-b-")[0];
  ASSERT_TRUE(writer.Put(target, "old!", 4));
  writer.SetMembers(View({"b"}));
  const auto owner = writer.OwnerOf(target);
  auto keys = KeysOwnedBy(owner == Addr("a") ? "c" : "a", 3, "short-");
  keys.push_back(target);
  std::vector<std::string> out(4, std::string(4, '?'));
  std::vector<KvGetItem> items;
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_TRUE(writer.Put(keys[i], "new!", 4));
    items.push_back({keys[i], out[i].data(), 4, {}});
  }
  for (bool automatic : {false, true}) {
    for (int empty : {1, 2}) {
      SCOPED_TRACE(automatic);
      SCOPED_TRACE(empty);
      KVClient reader(Pairs(), kNs, &t);
      reader.SetMembers(View({"b"}));
      t.reads.clear();
      t.empty_range_replies[owner] = empty;
      std::memset(out.back().data(), '?', 4);
      std::vector<ItemStatus> st;
      std::vector<size_t> lens;
      const auto hits = automatic ? reader.BatchGetAuto(items, &lens, &st)
                                  : reader.BatchGet(items, &st);
      EXPECT_EQ(hits, (std::vector<bool>{true, true, true, empty == 1}));
      EXPECT_EQ(st.at(3), empty == 1 ? ItemStatus::kOk : ItemStatus::kInvalid);
      if (empty == 1) {
        EXPECT_EQ(out.back(), "new!");
      }
      EXPECT_EQ(t.reads[owner], 2);
      EXPECT_EQ(t.reads[Addr("b")], 0);
    }
  }
}

TEST(DrainScalar, EmptyStatusReleasesCooldownTrial) {
  ScopedEnv cooldown("DFKV_PEER_COOLDOWN_MS", "50");
  ScopedEnv reroute("DFKV_RING_COOLDOWN_REROUTE", "0");
  NodesTransport t(false);
  KVClient writer(Pairs(), kNs, &t);
  const auto key = KeysOwnedBy("a", 1, "trial-")[0];
  ASSERT_TRUE(writer.Put(key, "keep", 4));
  for (const std::string mode : {"exact", "string", "buffer"}) {
    SCOPED_TRACE(mode);
    KVClient reader(Pairs(), kNs, &t);
    std::string out(4, '?');
    size_t len = 0;
    auto fetch = [&] {
      if (mode == "exact") return reader.Get(key, out.data(), 4);
      if (mode == "string") return reader.GetAuto(key, &out, 4);
      return reader.GetAuto(key, out.data(), 4, &len);
    };
    t.failing_reads = Addr("a");
    ASSERT_FALSE(fetch());
    t.failing_reads.clear();
    std::this_thread::sleep_for(std::chrono::milliseconds(70));
    t.truncate_range = true;
    const int before = t.reads[Addr("a")];
    EXPECT_FALSE(fetch());
    EXPECT_EQ(t.reads[Addr("a")], before + 1);
    t.truncate_range = false;
    EXPECT_TRUE(fetch());
    EXPECT_EQ(t.reads[Addr("a")], before + 2);
    EXPECT_EQ(out, "keep");
  }
}

TEST_P(DrainRouting, BodylessExistBatchNotFoundDoesNotDrain) {
  const auto key = KeysOwnedBy("b", 1, "no-body-")[0];
  ASSERT_TRUE(old_client.Put(key, "keep", 4));
  t.bodyless_exist_miss = client.OwnerOf(key);
  EXPECT_EQ(client.BatchExist({key}), std::vector<bool>{false});
  EXPECT_EQ(t.reads[t.bodyless_exist_miss], 1);
  EXPECT_EQ(t.reads[Addr("b")], 0);
}

TEST_P(DrainRouting, DrainAbortsWhenOwnerChangesMidRequest) {
  for (bool with_readback : {false, true}) {
    SCOPED_TRACE(with_readback);
    ScopedEnv rb("DFKV_RING_READBACK_MS", with_readback ? "60000" : "0");
    NodesTransport local_t(GetParam());
    KVClient writer(Pairs(), kNs, &local_t);
    KVClient reader(Pairs(), kNs, &local_t);
    reader.SetMembers(View({"b"}));
    if (with_readback) {
      reader.UseRegistryGateForTest(1000);
      MemberInfo marked{"self", "0.0.0.0", 0, 0};
      marked.info = "dfkv-remove-fanout=1;poll_ms=1000;readback=1";
      reader.OnRegistry(true, {marked});
    }

    const std::string key = KeysOwnedBy("b", 1, "mid-view-")[0];
    ASSERT_TRUE(writer.Put(key, "old!", 4));  // stored on b
    const std::string initial_owner = reader.OwnerOf(key);
    const std::string initial_id = (initial_owner == Addr("a")) ? "a" : "c";
    const std::string next_id = (initial_id == "a") ? "c" : "a";

    // Right after initial_owner answers kNotFound, a view update drains
    // initial_id too (while b stays draining), moving write ownership to
    // next_id. The stale kNotFound from initial_owner must not authorize
    // reading drainer b or Stage B read-back.
    local_t.on_range = [&](const std::string& node) {
      if (node != initial_owner) return;
      reader.SetMembers(View({"b", initial_id}));
    };
    std::string out(4, '?');
    std::vector<ItemStatus> st;
    const bool hit = GetParam()
                         ? bool(reader.BatchGet({{key, out.data(), 4, {}}}, &st)
                                    .at(0))
                         : reader.Get(key, out.data(), 4);
    local_t.on_range = {};
    EXPECT_FALSE(hit);
    if (GetParam()) {
      EXPECT_EQ(st.at(0), ItemStatus::kNotFound);
    }
    EXPECT_EQ(local_t.reads[Addr("b")], 0);
    EXPECT_EQ(local_t.removed_within_queries[Addr("b")], 0);
    EXPECT_EQ(reader.OwnerOf(key), Addr(next_id));
  }
}

TEST_P(DrainRouting, DrainRefusesClientRefusalsTruncatedRepliesAndCApiAnchored) {
  const auto k = KeysOwnedBy("b", 4, "capi-drain-");
  for (const auto& key : k) ASSERT_TRUE(old_client.Put(key, "old!", 4));

  // 1) Transport refusals (kResourceExhausted, kNoCompatibleRail) and
  // truncated replies never fall back to drainer b.
  const std::string owner0 = client.OwnerOf(k[0]);
  for (Status refusal :
       {Status::kResourceExhausted, Status::kNoCompatibleRail}) {
    t.custom_read_status[owner0] = refusal;
    std::string out(4, '?');
    std::vector<ItemStatus> st;
    EXPECT_FALSE(client.Get(k[0], out.data(), 4));
    EXPECT_FALSE(client.BatchGet({{k[0], out.data(), 4, {}}}, &st).at(0));
    EXPECT_EQ(st.at(0), ToItemStatus(refusal));
    EXPECT_FALSE(client.Exist(k[0]));
    EXPECT_FALSE(client.BatchExist({k[0]}).at(0));
    EXPECT_EQ(t.reads[Addr("b")], 0);
  }
  t.custom_read_status.clear();

  for (bool len_only : {false, true}) {
    t.truncate_range = !len_only;
    t.truncate_range_lengths = len_only;
    std::string out(4, '?'), str;
    size_t got = 99;
    std::vector<ItemStatus> st;
    EXPECT_FALSE(client.Get(k[0], out.data(), 4));
    EXPECT_FALSE(client.GetAuto(k[0], &str, 4));
    EXPECT_FALSE(client.GetAuto(k[0], out.data(), 4, &got));
    EXPECT_FALSE(client.BatchGet({{k[0], out.data(), 4, {}}}, &st).at(0));
    EXPECT_EQ(st.at(0), ItemStatus::kInvalid);
    EXPECT_EQ(t.reads[Addr("b")], 0);
  }
  t.truncate_range = false;
  t.truncate_range_lengths = false;

  if (GetParam()) {
    t.truncate_exist = true;
    EXPECT_FALSE(client.BatchExist({k[0]}).at(0));
    EXPECT_EQ(t.reads[Addr("b")], 0);
    t.truncate_exist = false;
  }

  // 2) C ABI anchored calls (with and without _st): mixed hit, authentic miss
  // (drains to b), length mismatch, and bad argument.
  const std::string anchor = k[0];
  ASSERT_TRUE(client.BatchPut({{k[1], "new!", 4, anchor}}).at(0));  // hit
  // k[2] absent on new owner -> drains to b ("old!")
  ASSERT_TRUE(client.BatchPut({{k[3], "longer", 6, anchor}}).at(0));  // mismatch
  dfkv_client_t c_handle = static_cast<dfkv_client_t>(&client);
  const void* key_ptrs[4] = {k[1].data(), k[2].data(), k[3].data(), ""};
  const uint64_t key_lens[4] = {k[1].size(), k[2].size(), k[3].size(), 0};
  const void* route_ptrs[4] = {anchor.data(), anchor.data(), anchor.data(),
                               anchor.data()};
  const uint64_t route_lens[4] = {anchor.size(), anchor.size(), anchor.size(),
                                  anchor.size()};
  std::vector<std::string> bufs(4, std::string(4, '?'));
  void* dsts[4] = {bufs[0].data(), bufs[1].data(), bufs[2].data(),
                   bufs[3].data()};
  const uint64_t sizes[4] = {4, 4, 4, 4};
  int hits[4] = {};
  uint8_t st_out[4] = {};

  t.reads[Addr("b")] = 0;
  ASSERT_EQ(dfkv_batch_get_anchored(c_handle, key_ptrs, key_lens, route_ptrs,
                                    route_lens, dsts, sizes, 4, hits),
            0);
  EXPECT_EQ(std::vector<int>(hits, hits + 4), (std::vector<int>{1, 1, 0, 0}));
  EXPECT_EQ(bufs[0], "new!");
  EXPECT_EQ(bufs[1], "old!");
  EXPECT_EQ(t.reads[Addr("b")], 1);

  ASSERT_EQ(dfkv_batch_get_st_anchored(c_handle, key_ptrs, key_lens, route_ptrs,
                                       route_lens, dsts, sizes, 4, hits,
                                       st_out),
            0);
  EXPECT_EQ(std::vector<int>(hits, hits + 4), (std::vector<int>{1, 1, 0, 0}));
  EXPECT_EQ(std::vector<uint8_t>(st_out, st_out + 4),
            (std::vector<uint8_t>{DFKV_ST_OK, DFKV_ST_OK,
                                  DFKV_ST_LENGTH_MISMATCH,
                                  DFKV_ST_BAD_ARGUMENT}));
  EXPECT_EQ(t.reads[Addr("b")], 2);

  uint64_t auto_lens[4] = {};
  ASSERT_EQ(dfkv_batch_get_auto_st_anchored(
                c_handle, key_ptrs, key_lens, route_ptrs, route_lens, dsts,
                sizes, 4, hits, auto_lens, st_out),
            0);
  EXPECT_EQ(std::vector<int>(hits, hits + 4), (std::vector<int>{1, 1, 0, 0}));
  EXPECT_EQ(std::vector<uint8_t>(st_out, st_out + 4),
            (std::vector<uint8_t>{DFKV_ST_OK, DFKV_ST_OK,
                                  DFKV_ST_LENGTH_MISMATCH,
                                  DFKV_ST_BAD_ARGUMENT}));
  EXPECT_EQ(t.reads[Addr("b")], 3);
}

// A drain-only change reaches a client through MDS discovery: the view epoch
// changes while placement does not.
TEST(DrainDiscovery, ADrainChangeIsAdoptedFromTheMds) {
  ScriptedTopologyMds mds(View({}));
  NodesTransport t(true);
  KVClient client({}, kNs, &t);
  client.StartMdsDiscovery({mds.endpoint()}, "drain", 10);
  ASSERT_TRUE(client.WaitForRing(5000));
  auto draining = [&] {
    return client.MetricsSnapshot().find("dfkv_client_ring_draining_members 1") !=
           std::string::npos;
  };
  EXPECT_FALSE(draining());
  mds.SetMembers(View({"b"}));
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!draining() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ASSERT_TRUE(draining());
  const std::string v(16, 'v');
  for (const auto& key : KeysOwnedBy("b", 4, "polled-")) {
    ASSERT_TRUE(client.Put(key, v.data(), v.size()));
    EXPECT_EQ(t.store[Addr("b")].count(K(key)), 0u);
  }
  client.StopMdsDiscovery();
}

// The node's side: kDrain is answered by the handler dfkv_server installs
// with DFKV_DRAIN on, and kInvalid without one (as by a node that predates
// the op).
Status SendDrain(const std::string& addr, const std::string& payload) {
  const int fd = net::Dial(addr, 2000, 2000);
  if (fd < 0) return Status::kIOError;
  char pre[kReqPrefix];
  EncodeReq(pre, WireOp::kDrain, BlockKey{}, 0, 0, payload.size());
  Status st = Status::kIOError;
  if (net::WriteAll(fd, pre, kReqPrefix) &&
      (payload.empty() || net::WriteAll(fd, payload.data(), payload.size()))) {
    char rp[kRespPrefix];
    uint64_t dlen = 0;
    if (!net::ReadAll(fd, rp, kRespPrefix) ||
        !DecodeResp(rp, &st, &dlen, wire_limits::kMdsMaxRespData))
      st = Status::kIOError;
  }
  ::close(fd);
  return st;
}

TEST(DrainNode, KDrainReachesTheHandlerAndIsRefusedWithoutOne) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "dfkv_drain_node";
  fs::remove_all(dir);
  fs::create_directories(dir);
  // Each SendDrain uses a new connection with its own handler thread.
  std::mutex calls_mu;
  std::vector<bool> calls;
  KvNodeServer srv(dir.string(), 1ull << 26);
  ASSERT_EQ(srv.Start(0), Status::kOk);
  const std::string addr = "127.0.0.1:" + std::to_string(srv.port());
  EXPECT_EQ(SendDrain(addr, std::string(1, '\1')), Status::kInvalid);
  srv.set_drain_handler([&calls_mu, &calls](bool on) {
    std::lock_guard<std::mutex> lock(calls_mu);
    calls.push_back(on);
    return on ? Status::kOk : Status::kIOError;
  });
  EXPECT_EQ(SendDrain(addr, std::string(1, '\1')), Status::kOk);
  EXPECT_EQ(SendDrain(addr, std::string(1, '\0')), Status::kIOError);
  EXPECT_EQ(SendDrain(addr, ""), Status::kInvalid);
  EXPECT_EQ(SendDrain(addr, "xy"), Status::kInvalid);
  srv.set_drain_handler(nullptr);
  EXPECT_EQ(SendDrain(addr, std::string(1, '\1')), Status::kInvalid);
  srv.Stop();  // Join all handler threads before reading their results.
  EXPECT_EQ(calls, (std::vector<bool>{true, false}));
  fs::remove_all(dir);
}

}  // namespace
